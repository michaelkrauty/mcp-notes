"""Search engine for notes using hybrid search."""

import asyncio
import logging
import re
from collections.abc import Callable, Iterable, Sequence
from dataclasses import replace
from datetime import datetime
from typing import Any, Literal, cast
from uuid import UUID

from vector_core import EmbeddingClient, QdrantStorage
from vector_core.embeddings.client import CircuitBreakerOpenError
from vector_core.embeddings.global_vocab import GlobalVocabulary
from vector_core.embeddings.sparse import SparseVector
from vector_core.search.rank_fusion import reciprocal_rank_fusion
from vector_core.storage.embedding_fragments import fragment_marker
from vector_core.storage.embedding_migration import active_embedding_collection
from vector_core.storage.hybrid import HybridSearcher
from vector_core.storage.hybrid import SearchResult as HybridResult
from vector_core.storage.models import (
    Condition,
    FieldCondition,
    Filter,
    Fusion,
    FusionQuery,
    GroupsResult,
    IsEmptyCondition,
    MatchAny,
    MatchValue,
    PayloadField,
    Prefetch,
    Range,
    Record,
    ScoredPoint,
)
from vector_core.storage.models import (
    SparseVector as QdrantSparseVector,
)

from mcp_notes.constants import in_category
from mcp_notes.indexing.indexer import (
    NOTES_ROOT_KEY,
    NoteIndexer,
    notes_codebase_id,
    notes_collection_name,
)
from mcp_notes.models import SearchResults
from mcp_notes.search.converters import convert_payload
from mcp_notes.search.filters import SearchFilters, filters_to_qdrant, parse_search_query
from mcp_notes.settings import settings
from mcp_notes.storage.filesystem import NoteStore

logger = logging.getLogger(__name__)


def _ranked(
    hits: Iterable[ScoredPoint], key: Callable[[ScoredPoint], Any] = lambda hit: hit.id
) -> list[ScoredPoint]:
    """Best first, and by ID where scores are equal, which Qdrant returns in arbitrary order."""
    return sorted(hits, key=lambda hit: (-hit.score, str(key(hit))))


def _source_id(point: ScoredPoint) -> int | str | UUID:
    marker = fragment_marker(point.payload or {})
    return marker["parent_id"] if marker else point.id


class NoteSearchEngine:
    """
    Search engine for notes using hybrid semantic + keyword search.

    Uses Qdrant's built-in RRF fusion for hybrid search.
    """

    def __init__(
        self,
        note_store: NoteStore | None = None,
        storage: QdrantStorage | None = None,
        embedder: EmbeddingClient | None = None,
        global_vocab: GlobalVocabulary | None = None,
    ):
        """
        Initialize search engine.

        Args:
            note_store: NoteStore instance
            storage: QdrantStorage instance
            embedder: EmbeddingClient instance
            global_vocab: GlobalVocabulary instance (uses singleton if not provided)
        """
        self.note_store = note_store or NoteStore()
        self.storage = storage or QdrantStorage()
        self.embedder = embedder or EmbeddingClient.from_settings(settings)
        self._global_vocab = global_vocab  # Use singleton if None
        self._collection_name: str | None = None

    @property
    def global_vocab(self) -> GlobalVocabulary:
        """Get GlobalVocabulary instance.

        Returns the instance passed to __init__, or the singleton after
        _ensure_global_vocab() is called.

        Raises:
            RuntimeError: If accessed before async initialization.
        """
        if self._global_vocab is None:
            raise RuntimeError(
                "GlobalVocabulary not initialized. Call await _ensure_global_vocab() first, "
                "or pass an instance to __init__."
            )
        return self._global_vocab

    async def _ensure_global_vocab(self) -> None:
        """Ensure GlobalVocabulary is initialized using singleton."""
        if self._global_vocab is None:
            self._global_vocab = GlobalVocabulary.get_instance()

    @property
    def collection_name(self) -> str:
        """Get collection name."""
        if self._collection_name is None:
            self._collection_name = notes_collection_name(self.note_store.base_dir)
        return self._collection_name

    def _ensure_vocabulary_registered(self) -> bool:
        """Check if GlobalVocabulary has notes codebase registered."""
        owner = notes_codebase_id(self.note_store.base_dir)
        if self.global_vocab.get_codebase_doc_count(owner) > 0:
            return True
        logger.warning("GlobalVocabulary not registered for notes, sparse search may be limited")
        return False

    async def _ready_collection(self) -> str:
        """Resolve once before embedding, retaining a physical query target.

        The indexer shares this engine's storage and embedder, so the binding
        its locked path makes is the one later searches confirm without the
        collection lock: a search by an engine already bound to the current
        generation does not wait for a note mutation in progress in this or
        another process. The first search in a process, or one after another
        client published a replacement, waits for the lock and binds there,
        migrating or failing closed as before.
        """
        await self._ensure_global_vocab()
        indexer = NoteIndexer(
            note_store=self.note_store,
            storage=self.storage,
            embedder=self.embedder,
            global_vocab=self.global_vocab,
        )
        # A search can publish a migration; the locked path registers it.
        async with indexer.read_operation() as generation:
            return generation.physical_name

    async def _readable_collection(self) -> tuple[str, CircuitBreakerOpenError | None]:
        try:
            return await self._ready_collection(), None
        except CircuitBreakerOpenError as error:
            # Only an unavailable identity service permits sparse/filter reads
            # of the retained target. Migration/source/schema errors still fail.
            collection = await active_embedding_collection(self.storage, self.collection_name)
            if collection is None:
                raise
            return collection, error

    async def _embed_query(
        self, query: str, readiness_error: CircuitBreakerOpenError | None
    ) -> list[float]:
        if readiness_error is not None:
            raise readiness_error
        return await self.embedder.embed_single_cached(query, role="query")

    async def search(
        self,
        query: str,
        mode: Literal["note", "chunk", "both"] = "both",
        limit: int | None = None,
        tags: list[str] | None = None,
        category: str | None = None,
        after: datetime | None = None,
        before: datetime | None = None,
        type_filter: Literal["note", "chunk", "glossary", "fact", "all"] | None = None,
        domain: str | None = None,
    ) -> SearchResults:
        """
        Search notes and glossary with hybrid semantic + keyword search.

        Args:
            query: Search query (supports filter syntax)
            mode: Search mode - "note" for file-level, "chunk" for sections, "both"
            limit: Max results (default from settings)
            tags: Additional tag filters
            category: Additional category filter
            after: Created at or after this time
            before: Created before this time
            type_filter: Filter by content type - "note", "chunk", "glossary", or "all"
            domain: Filter glossary entries by domain

        Returns:
            The results, and whether they are degraded
        """
        collection, readiness_error = await self._readable_collection()
        limit = limit or settings.search_limit_default

        # Parse query filters, which are about notes and just text in other searches
        others = type_filter in {"fact", "glossary"}
        filters = SearchFilters(query=query) if others else parse_search_query(query)

        # Merge explicit filters with query filters. Explicit tags and the
        # category are normalized to their stored form (the same as the
        # tag:/category: query syntax), or a caller-supplied "Work"/"my tag"
        # would silently match nothing.
        filters.add_tags(tags)
        if category:
            filters.set_category(category)
        filters.narrow_dates(after, before)

        qdrant_filters = await self._filter_conditions(collection, filters)
        if qdrant_filters is None:
            return SearchResults()
        if domain:
            qdrant_filters.append(FieldCondition(key="domain", match=MatchValue(value=domain)))

        # If no semantic query, fall back to listing
        if not filters.query.strip():
            return await self._filter_only_search(
                collection, qdrant_filters, mode, limit, type_filter
            )

        if not others:
            self._ensure_vocabulary_registered()

        rollup_notes = type_filter == "note" or (mode == "note" and type_filter in {None, "all"})
        group_by = (
            "note_id"
            if rollup_notes
            else {"fact": "fact_id", "glossary": "glossary_id"}.get(type_filter or "")
        )
        if type_filter in {None, "all"} and mode == "both":
            group_by = "embedding_fragment.parent_id"

        qdrant_filters.extend(self._semantic_type_filters(mode, type_filter))

        # Fuse more candidates than requested, as each ranking misses some of the other's
        fetch_limit = max(limit * 3, limit + 20)
        point_list, degraded = await self._query_hits(
            collection, filters.query, qdrant_filters, fetch_limit, group_by, readiness_error
        )
        valid = [
            point
            for point in point_list
            if convert_payload(point.payload or {}, point.score or 0.0) is not None
        ]
        if not rollup_notes:
            valid = self._replace_summaries(valid)
        winners = valid[:limit]
        display_payloads = await self._entity_display_payloads(collection, winners)

        results = SearchResults()
        results.degraded = degraded
        for point in winners:
            payload = point.payload or {}
            content = (
                payload.get("content")
                or payload.get("embedding_text")
                or payload.get("definition", "")
            )
            highlights = self._extract_highlights(content, filters.query) if content else []
            payload = display_payloads.get(point.id, payload)
            if rollup_notes:
                payload = {**payload, "type": "note"}
            result = convert_payload(payload, point.score or 0.0, highlights)
            if result is None:
                continue
            results.append(result)
        return results

    async def _filter_conditions(
        self, collection: str, filters: SearchFilters
    ) -> list[Condition] | None:
        """What a point must match to be ranked, or None if no point can match.

        Filtering the best matches instead would miss every match that ranks
        below them.
        """
        conditions = filters_to_qdrant(replace(filters, category=None))
        title = (filters.title_contains or "").casefold()
        if title or filters.category:
            # Passages have the category too, and may be all that is left of a note.
            only = FieldCondition(key="type", match=MatchValue(value="note"))
            records = self.storage.scroll_records(
                collection,
                [*conditions, only] if title else conditions,
                payload_fields=["note_id", "title", "category"],
            )
            found: set[str] = set()
            categories: set[str] = set()
            async for record in records:
                payload = record.payload or {}
                note_id, category = payload.get("note_id"), payload.get("category")
                if (
                    isinstance(note_id, str)
                    and title in str(payload.get("title") or "").casefold()
                    and (not filters.category or in_category(category, filters.category))
                ):
                    found.add(note_id)
                    categories.add(category or "")
            if not found:
                return None
            if filters.category:
                below = MatchAny(any=sorted(categories))
                conditions.append(FieldCondition(key="category", match=below))
            if title:
                conditions.append(FieldCondition(key="note_id", match=MatchAny(any=sorted(found))))
        return conditions

    @staticmethod
    def _replace_summaries(
        hits: list[ScoredPoint | HybridResult],
    ) -> list[ScoredPoint | HybridResult]:
        """Show the best passage of a note in place of its summary, if any passage matches.

        A summary only repeats the title and the opening, which the passages hold too.
        """
        passages: dict[str, ScoredPoint | HybridResult] = {}
        for hit in hits:
            if (hit.payload or {}).get("type") == "chunk":
                passages.setdefault((hit.payload or {})["note_id"], hit)
        shown: dict[int | str | UUID, ScoredPoint | HybridResult] = {}
        for hit in hits:
            payload = hit.payload or {}
            passage = passages.get(payload["note_id"]) if payload.get("type") == "note" else None
            if passage is None:
                shown.setdefault(hit.id, hit)
            elif passage.id not in shown:
                # It takes the rank of the summary, and so its score.
                shown[passage.id] = HybridResult(
                    id=cast(int | str, passage.id), score=hit.score, payload=passage.payload or {}
                )
        return list(shown.values())

    @staticmethod
    def _semantic_type_filters(mode: str, type_filter: str | None) -> list[Condition]:
        if type_filter is not None and type_filter in {"glossary", "fact", "chunk"}:
            return [FieldCondition(key="type", match=MatchValue(value=type_filter))]
        if type_filter == "note" or mode == "note":
            return [FieldCondition(key="type", match=MatchAny(any=["note", "chunk"]))]
        if mode == "chunk":
            return [FieldCondition(key="type", match=MatchValue(value="chunk"))]
        if type_filter is None:
            return [FieldCondition(key="type", match=MatchAny(any=["note", "chunk"]))]
        return []

    async def _query_hits(
        self,
        collection: str,
        query: str,
        conditions: list[Condition],
        fetch_limit: int,
        group_by: str | None,
        readiness_error: CircuitBreakerOpenError | None,
    ) -> tuple[Sequence[ScoredPoint | HybridResult], bool]:
        """Query complete passages, grouping distinct entities before fusion when requested."""
        query_filter = Filter(must=list(conditions)) if conditions else None
        client = await self.storage.get_client()

        # The per-modality prefetch pool must be at least as large as the
        # post-fusion fetch_limit. Otherwise a large limit is silently capped at
        # the fixed rrf_prefetch_limit candidates per modality, so RRF fusion is
        # starved and returns fewer results than requested even when more notes
        # genuinely match.
        prefetch_limit = max(settings.rrf_prefetch_limit, fetch_limit)

        # Try hybrid search with graceful degradation to sparse-only
        degraded = False
        sparse_vector = self.global_vocab.vectorize_query(query)
        point_list: Sequence[ScoredPoint | HybridResult]

        try:
            # Get dense embeddings for hybrid search
            dense_vector = await self._embed_query(query, readiness_error)

            # Perform hybrid search with RRF fusion
            if group_by:
                if group_by == "embedding_fragment.parent_id":
                    return await self._source_query_hits(
                        collection, conditions, sparse_vector, dense_vector, prefetch_limit
                    ), False
                point_list = await HybridSearcher(
                    self.storage, dense_weight=1.0, sparse_weight=1.0
                ).search(
                    collection=collection,
                    dense_query=dense_vector,
                    sparse_query=sparse_vector,
                    limit=fetch_limit,
                    # Declared more narrowly than the Filter that it is put into
                    filter_conditions=cast(list[FieldCondition], conditions),
                    group_by=group_by,
                )
            else:
                points = await client.query_points(
                    collection,
                    prefetch=[
                        Prefetch(
                            query=QdrantSparseVector(
                                indices=sparse_vector.indices,
                                values=sparse_vector.values,
                            ),
                            using="sparse",
                            limit=prefetch_limit,
                            filter=query_filter,
                        ),
                        Prefetch(
                            query=dense_vector,
                            using="dense",
                            limit=prefetch_limit,
                            filter=query_filter,
                        ),
                    ],
                    query=FusionQuery(fusion=Fusion.RRF),
                    limit=fetch_limit,
                )
                point_list = _ranked(points.points)
        except CircuitBreakerOpenError as e:
            # Embedding service unavailable - fall back to sparse-only search
            logger.warning(
                "Embedding service unavailable, falling back to sparse-only search: %s", e
            )
            degraded = True

            if group_by:
                if group_by == "embedding_fragment.parent_id":
                    return await self._source_query_hits(
                        collection, conditions, sparse_vector, None, fetch_limit
                    ), True
                grouped_response = await client.query_points_groups(
                    collection,
                    query=QdrantSparseVector(
                        indices=sparse_vector.indices, values=sparse_vector.values
                    ),
                    using="sparse",
                    group_by=group_by,
                    group_size=1,
                    limit=fetch_limit,
                    query_filter=query_filter,
                )
                # Like the hybrid search, which orders groups with equal scores by their own ID
                groups = sorted(
                    grouped_response.groups, key=lambda group: (-group.hits[0].score, str(group.id))
                )
                point_list = [hit for group in groups for hit in group.hits]
            else:
                points = await client.query_points(
                    collection,
                    query=QdrantSparseVector(
                        indices=sparse_vector.indices,
                        values=sparse_vector.values,
                    ),
                    using="sparse",
                    limit=fetch_limit,
                    query_filter=query_filter,
                )
                point_list = _ranked(points.points)

        return point_list, degraded

    async def _source_query_hits(
        self,
        collection: str,
        conditions: list[Condition],
        sparse_vector: SparseVector,
        dense_vector: list[float] | None,
        limit: int,
    ) -> list[HybridResult]:
        """Group modern source fragments while keeping markerless legacy records searchable."""
        client = await self.storage.get_client()
        missing_parent = IsEmptyCondition(is_empty=PayloadField(key="embedding_fragment.parent_id"))

        async def modality(
            query: list[float] | QdrantSparseVector, using: str
        ) -> list[ScoredPoint]:
            grouped, legacy = await asyncio.gather(
                client.query_points_groups(
                    collection,
                    query=query,
                    using=using,
                    group_by="embedding_fragment.parent_id",
                    group_size=1,
                    limit=limit,
                    query_filter=Filter(must=list(conditions)),
                ),
                client.query_points(
                    collection,
                    query=query,
                    using=using,
                    limit=limit,
                    query_filter=Filter(must=[*conditions, missing_parent]),
                ),
            )
            hits = [hit for group in grouped.groups for hit in group.hits]
            return _ranked([*hits, *legacy.points], key=_source_id)[:limit]

        queries = []
        if dense_vector is not None:
            queries.append(modality(dense_vector, "dense"))
        queries.append(
            modality(
                QdrantSparseVector(indices=sparse_vector.indices, values=sparse_vector.values),
                "sparse",
            )
        )
        ranked = await asyncio.gather(*queries)

        if dense_vector is None:
            return [
                HybridResult(id=cast(int | str, hit.id), score=hit.score, payload=hit.payload or {})
                for hit in ranked[0]
            ]
        fused = reciprocal_rank_fusion(ranked, key=_source_id, limit=limit, k=settings.rrf_k)
        results = []
        for result in fused:
            # RRF's first-seen item is always dense when both modalities found
            # the source. Show its strongest passage instead, dense first on ties.
            branch, rank = min(result.ranks.items(), key=lambda pair: pair[1])
            hit = ranked[branch][rank - 1]
            results.append(
                HybridResult(
                    id=cast(int | str, hit.id), score=result.score, payload=hit.payload or {}
                )
            )
        return results

    async def _entity_display_payloads(
        self, collection: str, winners: Sequence[ScoredPoint | HybridResult | Record]
    ) -> dict[int | str | UUID, dict]:
        """Hydrate entity fields and note ownership while retaining each winning snippet."""
        parents = {}
        for point in winners:
            payload = point.payload or {}
            if payload.get("type") in ("note", "chunk"):
                # Derived fragments can omit the root. Older chunks use a boolean
                # instead of a lineage marker and have no parent to look up.
                if payload.get(NOTES_ROOT_KEY) is not None or not isinstance(
                    payload.get("embedding_fragment"), dict
                ):
                    continue
            elif payload.get("type") not in ("fact", "glossary"):
                continue
            marker = fragment_marker(payload)
            if marker is not None and marker["index"] > 0:
                parents[point.id] = marker["parent_id"]
        if not parents:
            return {}
        client = await self.storage.get_client()
        records = await client.retrieve(
            collection,
            ids=list(set(parents.values())),
            with_vectors=False,
            with_payload=[
                "type",
                "note_id",
                NOTES_ROOT_KEY,
                "fact_id",
                "subject",
                "predicate",
                "object",
                "subject_type",
                "object_type",
                "context",
                "created",
                "modified",
                "glossary_id",
                "term",
                "expansion",
                "definition",
                "domain",
                "embedding_fragment",
            ],
        )
        canonical = {record.id: record.payload or {} for record in records}
        hydrated = {}
        for point in winners:
            if point.id not in parents:
                continue
            parent = canonical.get(parents[point.id], {})
            child = point.payload or {}
            marker = fragment_marker(child)
            parent_marker = fragment_marker(parent)
            entity_key = "note_id" if child["type"] == "chunk" else f"{child['type']}_id"
            if (
                marker is None
                or parent_marker is None
                or parent_marker["index"] != 0
                or parent_marker["parent_id"] != parents[point.id]
                or parent_marker["source_hash"] != marker["source_hash"]
                or parent.get("type") != child["type"]
                or not child.get(entity_key)
                or parent.get(entity_key) != child[entity_key]
            ):
                if entity_key == "note_id":
                    # An orphan still has a searchable snippet. Give it a nonmatching
                    # owner, not the absent marker of a legacy note locatable by UUID.
                    hydrated[point.id] = {**child, NOTES_ROOT_KEY: ""}
                    continue
                raise ValueError("Winning embedding fragment has no matching canonical source")
            display = {key: value for key, value in parent.items() if key != "embedding_fragment"}
            hydrated[point.id] = {**child, **display}
        return hydrated

    async def _filter_only_search(
        self,
        collection: str,
        qdrant_filters: list[Condition],
        mode: Literal["note", "chunk", "both"],
        limit: int,
        type_filter: Literal["note", "chunk", "glossary", "fact", "all"] | None,
    ) -> SearchResults:
        """Search using filters only (no semantic query)."""
        # Without text, list summaries unless a specific record type was requested.
        if type_filter is None or type_filter == "all":
            type_filter = "chunk" if mode == "chunk" else "note"
        qdrant_filters.append(FieldCondition(key="type", match=MatchValue(value=type_filter)))

        points = self.storage.scroll_records(
            collection,
            filter_conditions=[
                *qdrant_filters,
                Filter(
                    must_not=[
                        FieldCondition(key="embedding_fragment.index", range=Range(gt=0)),
                    ]
                ),
            ],
            limit=limit,
        )

        # An invalid record must not consume a result slot or hide the next page.
        results = SearchResults()
        async for point in points:
            result = convert_payload(point.payload or {}, score=1.0)
            if result is not None:
                results.append(result)
                if len(results) == limit:
                    break
        return results

    def _extract_highlights(self, content: str, query: str, max_highlights: int = 3) -> list[str]:
        """
        Extract highlight snippets around query terms.

        Args:
            content: Full content
            query: Query string
            max_highlights: Max snippets to return

        Returns:
            List of highlight snippets
        """
        highlights = []
        query_terms = query.lower().split()
        content_lower = content.lower()

        for term in query_terms:
            if len(term) < 3:
                continue

            # Find occurrences
            for match in re.finditer(re.escape(term), content_lower):
                start = max(0, match.start() - 50)
                end = min(len(content), match.end() + 50)

                # Expand to word boundaries
                while start > 0 and content[start - 1] not in " \n":
                    start -= 1
                while end < len(content) and content[end] not in " \n":
                    end += 1

                snippet = content[start:end].strip()
                if start > 0:
                    snippet = "..." + snippet
                if end < len(content):
                    snippet = snippet + "..."

                if snippet not in highlights:
                    highlights.append(snippet)

                if len(highlights) >= max_highlights:
                    break

            if len(highlights) >= max_highlights:
                break

        return highlights

    async def find_similar(
        self,
        note_id: UUID,
        limit: int = 5,
    ) -> SearchResults:
        """
        Find notes similar to a given note.

        Args:
            note_id: Source note UUID
            limit: Max results

        Returns:
            List of similar notes (excluding the source)
        """
        collection, _ = await self._readable_collection()
        client = await self.storage.get_client()
        source_filter = Filter(
            must=[
                FieldCondition(key="note_id", match=MatchValue(value=str(note_id))),
                FieldCondition(key="type", match=MatchValue(value="chunk")),
            ]
        )
        target_filter = Filter(
            must=[FieldCondition(key="type", match=MatchValue(value="chunk"))],
            must_not=[FieldCondition(key="note_id", match=MatchValue(value=str(note_id)))],
        )
        best: dict[int | str, tuple[int | str | UUID, float]] = {}

        async def targets(vector: list[float]) -> GroupsResult:
            return await client.query_points_groups(
                collection,
                query=vector,
                using="dense",
                group_by="note_id",
                group_size=1,
                limit=limit,
                query_filter=target_filter,
                with_payload=False,
                with_vectors=False,
            )

        offset = None
        while True:
            sources, offset = await client.scroll(
                collection,
                scroll_filter=source_filter,
                offset=offset,
                limit=128,
                with_vectors=["dense"],
                with_payload=False,
            )
            vectors: list[list[float]] = []
            for source in sources:
                vector = source.vector
                if not isinstance(vector, dict) or not vector.get("dense"):
                    raise ValueError("Indexed note chunk has no dense vector")
                vectors.append(cast(list[float], vector["dense"]))
            # Bound outstanding requests, not source coverage. Each passage
            # retains its own target ranking and all pages are processed.
            for start in range(0, len(vectors), 8):
                async with asyncio.TaskGroup() as batch:
                    tasks = [
                        batch.create_task(targets(vector)) for vector in vectors[start : start + 8]
                    ]
                for task in tasks:
                    response = task.result()
                    for group in response.groups:
                        for hit in group.hits:
                            if group.id not in best or hit.score > best[group.id][1]:
                                best[group.id] = (hit.id, hit.score)
            if offset is None:
                break
        ranked = sorted(best.items(), key=lambda item: (-item[1][1], str(item[0])))
        winners = [hit for _, hit in ranked[:limit]]
        results = SearchResults()
        if not winners:
            return results
        records = await client.retrieve(
            collection,
            ids=[point_id for point_id, _ in winners],
            with_payload=True,
            with_vectors=False,
        )
        payloads = {record.id: record.payload or {} for record in records}
        payloads.update(await self._entity_display_payloads(collection, records))
        for point_id, score in winners:
            result = convert_payload({**payloads.get(point_id, {}), "type": "note"}, score)
            if result is not None:
                results.append(result)
        return results

    async def close(self) -> None:
        """Close connections safely."""
        if self.storage is not None:
            await self.storage.close()
        if self.embedder is not None:
            await self.embedder.close()
