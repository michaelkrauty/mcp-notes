"""Note indexer using vector-core."""

import asyncio
import hashlib
import logging
import math
from collections.abc import AsyncIterator, Callable, Iterable
from contextlib import asynccontextmanager
from contextvars import ContextVar
from datetime import UTC, datetime
from functools import cached_property
from pathlib import Path
from typing import TYPE_CHECKING
from uuid import UUID

from vector_core import (
    EmbeddingClient,
    QdrantStorage,
    create_hybrid_point_with_key,
    generate_collection_name,
    generate_point_id,
)
from vector_core.embeddings.global_vocab import GlobalVocabulary
from vector_core.errors import CircuitBreakerOpenError
from vector_core.storage.embedding_fragments import (
    FRAGMENT_KEY,
    fragment_point,
    is_derived_fragment,
    upsert_fragment_group,
)
from vector_core.storage.embedding_migration import (
    CollectionGeneration,
    current_embedding_binding,
    embedding_collection_lock,
)
from vector_core.storage.embedding_sources import stored_embedding_text
from vector_core.storage.models import (
    FieldCondition,
    Filter,
    IsEmptyCondition,
    MatchAny,
    MatchValue,
    PayloadField,
    PayloadSchemaType,
    PointStruct,
    Range,
)
from vector_core.storage.qdrant import sparse_indices

from mcp_notes.indexing.chunker import chunk_note, generate_note_summary
from mcp_notes.models import IndexStatus
from mcp_notes.settings import settings
from mcp_notes.storage.filesystem import NoteStore
from mcp_notes.storage.parser import ParsedNote, parse_note

if TYPE_CHECKING:
    from mcp_notes.facts import SourceIntegrityManager

logger = logging.getLogger(__name__)

# The old registration mixed all roots and has no per-document ownership.
NOTES_CODEBASE_ID = "notes"
NOTE_INDEX_VERSION = "complete-spans-v1"
# Payload field naming the notes directory that wrote a note or chunk point.
# Not part of the note hash or index policy, so adding it reindexes nothing.
NOTES_ROOT_KEY = "notes_root"

MAX_PARSE_ERROR_DETAILS = 20

_NOTE_POINTS = FieldCondition(key="type", match=MatchAny(any=["note", "chunk"]))

# A shared generation can have several contributing roots. Process-wide,
# because the indexer a search creates for one query can be the publisher.
_registered_generations: set[tuple[str, str]] = set()


def notes_root_id(base_dir: str | Path) -> str:
    """Directory identity shared by a note's points and its vocabulary registration."""
    resolved = str(Path(base_dir).resolve())
    return hashlib.sha256(resolved.encode()).hexdigest()[:16]


def notes_codebase_id(base_dir: str | Path) -> str:
    """Vocabulary owner for one notes directory, independent of its collection."""
    return f"{NOTES_CODEBASE_ID}:{notes_root_id(base_dir)}"


def notes_collection_name(base_dir: str | Path) -> str:
    """Use the same directory as the vocabulary owner, including through symlinks."""
    return settings.collection_name or generate_collection_name(
        str(Path(base_dir).resolve()), prefix=settings.collection_prefix
    )


class _NoteOwnershipError(ValueError):
    """A write would replace points that may belong to another notes directory."""


class NoteIndexer:
    """
    Indexes notes into Qdrant for hybrid search.

    Uses vector-core components:
    - EmbeddingClient for dense vectors
    - GlobalVocabulary for cross-codebase sparse vectors (two-pass indexing)
    - QdrantStorage for vector storage
    """

    def __init__(
        self,
        note_store: NoteStore | None = None,
        storage: QdrantStorage | None = None,
        embedder: EmbeddingClient | None = None,
        global_vocab: GlobalVocabulary | None = None,
        get_integrity: Callable[[], "SourceIntegrityManager"] | None = None,
    ):
        """
        Initialize indexer.

        Args:
            note_store: NoteStore instance (created if not provided)
            storage: QdrantStorage instance (created if not provided)
            embedder: EmbeddingClient instance (created if not provided)
            global_vocab: GlobalVocabulary instance (uses singleton if not provided)
            get_integrity: Getter of the manager that is told about changed fact sources
        """
        self.note_store = note_store or NoteStore()
        self.storage = storage or QdrantStorage()
        self.embedder = embedder or EmbeddingClient.from_settings(settings)
        self._global_vocab = global_vocab  # Use singleton if None
        self._get_integrity = get_integrity
        self._collection_name: str | None = None
        self._operation_generation: ContextVar[tuple[object, CollectionGeneration] | None] = (
            ContextVar("notes_collection_generation", default=None)
        )
        # Pinned by read_operation() when it reads without the collection lock.
        self._read_generation: ContextVar[tuple[object, CollectionGeneration] | None] = ContextVar(
            "notes_read_generation", default=None
        )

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
        """Get the physical target captured by the current operation or read."""
        generation = self._pinned_generation()
        if generation is not None:
            return generation.physical_name
        return self.logical_collection_name

    def _pinned_generation(self) -> CollectionGeneration | None:
        """The generation the current task's locked operation, else its read, pinned."""
        for pinned in (self._operation_generation, self._read_generation):
            binding = pinned.get()
            if binding is not None and binding[0] is asyncio.current_task():
                return binding[1]
        return None

    @property
    def logical_collection_name(self) -> str:
        """Get collection name based on notes directory."""
        if self._collection_name is None:
            self._collection_name = notes_collection_name(self.note_store.base_dir)
        return self._collection_name

    @cached_property
    def codebase_id(self) -> str:
        """The registration shared by all generations of this notes directory."""
        return notes_codebase_id(self.note_store.base_dir)

    @property
    def notes_root(self) -> str:
        """Stable, non-reversible identifier of the notes directory, stored on its points."""
        return self.codebase_id.removeprefix(f"{NOTES_CODEBASE_ID}:")

    @asynccontextmanager
    async def collection_operation(self) -> AsyncIterator[CollectionGeneration]:
        """Hold the migration lock and pin one physical target for a mutation.

        A generation this process just published is registered with the
        vocabulary before the operation runs.
        """
        from mcp_notes.indexing.migration import ensure_notes_collection  # noqa: PLC0415

        binding = self._operation_generation.get()
        if binding is not None and binding[0] is asyncio.current_task():
            yield binding[1]
            return
        async with embedding_collection_lock(self.storage, self.logical_collection_name):
            generation = await ensure_notes_collection(self, lock_held=True)
            token = self._operation_generation.set((asyncio.current_task(), generation))
            try:
                await self._register_published_generation(generation)
                yield generation
            finally:
                self._operation_generation.reset(token)

    async def current_generation(self) -> CollectionGeneration | None:
        """Return the generation this client is still bound to, without the lock.

        vector-core's current_embedding_binding() confirms, without waiting
        for the collection lock, that an earlier collection_operation() bound
        this indexer's storage, logical collection and embedder, and that the
        binding is still the active, verified generation. None leaves the
        decision to the locked path: the client is unbound (its first
        operation in a process) or its identity unresolved, the generation
        was superseded or no longer verifies, or this process published it
        and has not yet registered it with the vocabulary.
        """
        generation = await current_embedding_binding(
            self.storage, self.logical_collection_name, self.embedder
        )
        if generation is None or (
            generation.migrated
            and (generation.physical_name, self.codebase_id) not in _registered_generations
        ):
            return None
        return generation

    @asynccontextmanager
    async def read_operation(self) -> AsyncIterator[CollectionGeneration]:
        """Pin one physical target for a read, taking the lock only to bind.

        A client already bound to the current generation reads it without the
        collection lock (current_generation()), so the read does not wait for
        a mutation in progress in this or another process; mutations still
        serialize with each other under the lock. Otherwise this is exactly
        collection_operation(): it waits for the lock, binds, migrates if
        needed, registers a generation this process published and holds the
        lock for the read. Never write inside a read operation.
        """
        pinned = self._pinned_generation()
        if pinned is not None:
            yield pinned
            return
        generation = await self.current_generation()
        if generation is None:
            async with self.collection_operation() as generation:
                yield generation
            return
        token = self._read_generation.set((asyncio.current_task(), generation))
        try:
            yield generation
        finally:
            self._read_generation.reset(token)

    async def ensure_collection(self) -> None:
        """Ensure a compatible generation and its note payload indexes."""
        async with self.collection_operation():
            await self._ensure_payload_indexes()

    async def _ensure_payload_indexes(self) -> None:
        """Ensure Qdrant collection exists with payload indexes."""
        if not await self.storage.collection_exists(self.collection_name):
            await self.storage.create_collection(self.collection_name)
            logger.info(f"Created collection: {self.collection_name}")

        # Ensure payload indexes for efficient filtering (idempotent)
        await self.storage.ensure_payload_indexes(
            self.collection_name,
            [
                ("type", PayloadSchemaType.KEYWORD),
                ("note_id", PayloadSchemaType.KEYWORD),
                ("tags", PayloadSchemaType.KEYWORD),
                ("category", PayloadSchemaType.KEYWORD),
            ],
        )

    async def index_all(
        self, force: bool = False, *, retry_timeout: float | None = None
    ) -> IndexStatus:
        """Index notes into a compatible generation under the collection lock.

        ``retry_timeout`` replaces how long each embedding request is retried,
        for a caller that someone waits for.
        """
        async with self.collection_operation():
            return await self._index_all(force=force, retry_timeout=retry_timeout)

    async def _index_all(
        self, force: bool = False, *, retry_timeout: float | None = None
    ) -> IndexStatus:
        """
        Index all notes using two-pass GlobalVocabulary pattern.

        Pass 1: Collect tokens from all content and register with GlobalVocabulary
        Pass 2: Generate embeddings and sparse vectors, upsert to Qdrant

        A note that is left as it is contributes the tokens its points hold: an
        earlier release may have split its text differently, and a later write
        retires what is stored. A note whose points hold no usable keywords, as
        after the vocabulary was deleted, is indexed again.

        Between the passes, notes whose markdown file is gone are removed from
        the index; pass 1 has already left them out of the registration, and
        this store's notes that keep their points without a parsed source are
        registered as stored. Notes pass 2 does not finish keep their
        registration corrected to what is actually stored for them.

        Args:
            force: If True, reindex everything. If False, incremental update.
            retry_timeout: See index_all()

        Returns:
            IndexStatus with results
        """
        await self._ensure_global_vocab()
        await self.ensure_collection()

        if (get_integrity := self._get_integrity) is not None:
            self.note_store.retry_deleted_sources(
                lambda note_id: get_integrity().mark_note_deleted(note_id)
            )

        # Notes with points before pass 2, including chunk-only groups
        held: dict[str, list[set[str]]] = {}
        indexed: dict[str, str] = {}
        if force:
            stored, foreign = await self._stored_note_ids()
        else:
            held, stored, foreign = await self._stored_documents()
            indexed = await self._get_indexed_hashes()

        # Single pass: collect notes to index AND tokens for GlobalVocabulary
        # (Previously iterated twice - once for notes, once for tokens)
        notes_to_index: list[tuple[ParsedNote, str | None, list[set[str]]]] = []
        tokens_per_doc: list[set[str]] = []
        total_notes = 0
        seen: set[str] = set()

        for parsed, category in self.note_store.iter_all():
            total_notes += 1
            note_id = str(parsed.id)
            if note_id in foreign:
                raise _NoteOwnershipError(f"Note {note_id} is indexed by another notes directory")
            seen.add(note_id)

            # GlobalVocabulary needs ALL notes for IDF statistics
            if note_id in held and indexed.get(note_id) == self._hash_note(parsed, category):
                tokens_per_doc.extend(held[note_id])
                continue

            # Keep the registered sets in case pass 2 does not finish the note
            note_tokens = self._note_token_sets(parsed)
            tokens_per_doc.extend(note_tokens)
            notes_to_index.append((parsed, category, note_tokens))

        parse_errors = self.note_store.get_parse_errors()
        parse_error_details = [e.to_dict() for e in parse_errors[:MAX_PARSE_ERROR_DETAILS]]

        self._register_vocabulary(tokens_per_doc)

        if not force:
            await self._mark_notes_root(stored & seen)
        removed, vanished_removed = await self._remove_vanished_notes(
            stored - seen, found_notes=bool(seen), force=force
        )
        # Half-written notes; a removed note's pending summary went with it
        pending = {note_id for note_id, note_hash in indexed.items() if not note_hash}
        pending -= removed | foreign

        if not notes_to_index:
            logger.info("No notes to index")
            return IndexStatus(
                total_notes=total_notes,
                indexed_notes=total_notes,
                last_indexed=datetime.now(UTC),
                index_healthy=not pending and vanished_removed,
                parse_errors=len(parse_errors),
                parse_error_details=parse_error_details,
            )

        await self._mark_edited_sources([parsed for parsed, _, _ in notes_to_index])

        finished, error = await self._index_changed_notes(
            notes_to_index, stored, replace=force, retry_timeout=retry_timeout
        )
        indexed_count = len(finished)
        pending -= {str(note_id) for note_id in finished}
        logger.info(f"Indexed {indexed_count}/{len(notes_to_index)} notes")

        # Account for notes that were already up to date (skipped this pass) plus
        # the ones we just indexed successfully. A note whose indexing raised is
        # not counted as indexed, and the index is only healthy if every note that
        # needed indexing succeeded and every deleted note was removed.
        previously_indexed = total_notes - len(notes_to_index)
        indexed_notes = previously_indexed + indexed_count
        index_healthy = indexed_count == len(notes_to_index) and not pending and vanished_removed
        if not index_healthy:
            logger.warning(
                f"Indexing incomplete: {indexed_count}/{len(notes_to_index)} "
                "notes indexed successfully"
            )

        return IndexStatus(
            total_notes=total_notes,
            indexed_notes=indexed_notes,
            last_indexed=datetime.now(UTC),
            index_healthy=index_healthy,
            error=error,
            parse_errors=len(parse_errors),
            parse_error_details=parse_error_details,
        )

    async def _index_changed_notes(
        self,
        notes: list[tuple[ParsedNote, str | None, list[set[str]]]],
        previously_stored: set[str],
        *,
        replace: bool,
        retry_timeout: float | None,
    ) -> tuple[list[UUID], str | None]:
        """Pass 2 of index_all: write these notes, given their registered token sets.

        An embedding outage ends it, as every other note would wait it out in turn.

        Returns:
            The notes whose points are complete, and the outage, if any
        """
        started = 0
        finished: list[UUID] = []
        outage = None
        try:
            for parsed, category, _ in notes:
                started += 1
                try:
                    new_chunk_count = await self._index_note(
                        parsed, category, replace=replace, retry_timeout=retry_timeout
                    )
                    if not replace:
                        # Incremental re-index can shrink a note; upsert replaces
                        # same-ID chunks but cannot remove the chunks left over from a
                        # previous, larger version. Prune them.
                        await self._delete_orphan_chunks(parsed.id, new_chunk_count)
                    await self._complete_note_index(parsed, category)
                    finished.append(parsed.id)
                except CircuitBreakerOpenError as e:
                    remaining = len(notes) - started
                    logger.error(f"Embedding unavailable, leaving out {remaining} more notes: {e}")
                    outage = str(e)
                    break
                except Exception as e:
                    logger.error(f"Failed to index note {parsed.id}: {e}")
        finally:
            # Runs on cancellation too, best-effort: an interrupted pass leaves
            # the current note part written and later notes unwritten, all
            # registered by pass 1 as if indexed.
            complete = set(finished)
            await self._reconcile_unfinished_notes(
                [
                    (parsed.id, registered, position < started)
                    for position, (parsed, _, registered) in enumerate(notes)
                    if parsed.id not in complete
                ],
                previously_stored,
            )
        return finished, outage

    # ------------------------------------------------------------------
    # Sparse vocabulary accounting
    #
    # Single-note writes keep the notes contribution to GlobalVocabulary
    # current with incremental deltas instead of re-registering the whole
    # corpus on every write; index_all re-registers it from the source notes,
    # removes the notes whose file is gone, which that leaves out, adds back
    # what is stored for the ones it keeps without a parsed source, and then
    # corrects it for any note it failed to write, and a process that
    # publishes a migrated generation registers what that generation stores.
    # Two invariants keep sparse retrieval honest:
    #
    # 1. A note's terms are in the vocabulary before the note is vectorized.
    #    ``vectorize_document`` silently drops unknown tokens, so a term
    #    registered late never reaches the sparse vectors of the note that
    #    introduced it.
    # 2. The contribution describes exactly the indexed notes. Its document
    #    count and document frequencies feed the IDF weights of every codebase
    #    sharing the vocabulary database.
    #
    # As in index_all, each canonical point is one vocabulary document: the
    # summary, whose text ``_index_note`` stores in ``embedding_text``, and
    # each chunk, stored in ``content``. The removal side reads the tokens back
    # from the point's sparse vector (see registered_tokens()), so adding and
    # retiring a note count the same tokens, whichever release indexed it, and
    # repeated edits cannot leak document frequency. Derived fragments are
    # dense slices of the same text, not further documents.
    # ------------------------------------------------------------------

    def _note_token_sets(self, parsed: ParsedNote) -> list[set[str]]:
        """Token sets for the points ``_index_note`` writes: the summary, then each chunk."""
        texts = [generate_note_summary(parsed)]
        texts.extend(chunk.content for chunk in chunk_note(parsed, self.embedder))
        return [set(self.global_vocab.tokenize(text)) for text in texts]

    async def _stored_texts(
        self, *conditions: FieldCondition
    ) -> AsyncIterator[tuple[str, str | None, str, list[int] | None]]:
        """ID, owner, text and sparse indices of each matching canonical point.

        The text is empty for a point whose payload predates retained embedding
        text. It still counts as a document.
        """
        async for record in self.storage.scroll_records(
            self.collection_name,
            [*conditions, _NOTE_POINTS],
            payload_fields=[
                "note_id",
                NOTES_ROOT_KEY,
                "embedding_text",
                "embedding_text_field",
                "content",
                FRAGMENT_KEY,
            ],
            with_vectors=["sparse"],
        ):
            payload = record.payload or {}
            if is_derived_fragment(payload):
                continue
            try:
                text = stored_embedding_text(payload)
            except ValueError:
                text = None
            if text is None:
                text = payload.get("content")
            yield (
                payload["note_id"],
                payload.get(NOTES_ROOT_KEY),
                text if isinstance(text, str) else "",
                sparse_indices(record),
            )

    async def _stored_token_sets(
        self, *conditions: FieldCondition
    ) -> list[tuple[str, str | None, set[str]]]:
        """ID, owner and registered tokens for each matching canonical point."""
        return [
            (note_id, root, self.global_vocab.registered_tokens(text, indices))
            async for note_id, root, text, indices in self._stored_texts(*conditions)
        ]

    async def _stored_documents(
        self,
    ) -> tuple[dict[str, list[set[str]]], set[str], set[str]]:
        """Reusable token sets, stored note IDs and IDs reserved by other roots.

        A missing keyword vector, or one referring to a vocabulary that no
        longer exists, makes the whole note ineligible for reuse.
        """
        documents: dict[str, list[set[str]]] = {}
        unusable: set[str] = set()
        foreign: set[str] = set()
        async for note_id, root, text, indices in self._stored_texts():
            if root is not None and root != self.notes_root:
                foreign.add(note_id)
                continue
            tokens = self.global_vocab.vector_tokens(text, indices)
            if tokens is None:
                tokens = set(self.global_vocab.tokenize(text))
                if tokens:
                    unusable.add(note_id)
            documents.setdefault(note_id, []).append(tokens)
        stored = documents.keys() - foreign
        for note_id in unusable | foreign:
            documents.pop(note_id, None)
        return documents, stored, foreign

    async def _indexed_token_sets(self, note_id: UUID) -> list[set[str]]:
        """Token sets currently registered for a note, one per stored canonical point.

        An unindexed note has no points and contributes nothing.
        """
        stored = await self._stored_token_sets(
            FieldCondition(key="note_id", match=MatchValue(value=str(note_id)))
        )
        if stored:
            owned, unmarked = self._classify_notes((key, root) for key, root, _ in stored)
            if not owned and not (unmarked and self.note_store.locate(note_id)):
                raise _NoteOwnershipError(f"Cannot establish ownership of indexed note {note_id}")
        return [tokens for _, _, tokens in stored]

    def _retire_legacy_vocabulary(self) -> None:
        # Only retire the aggregate after a successful scoped registration.
        # Unregister also handles old contributions with no document count.
        try:
            self.global_vocab.unregister_codebase(NOTES_CODEBASE_ID)
        except Exception as e:
            logger.warning(f"Could not retire the legacy notes vocabulary; will retry: {e}")

    def _register_vocabulary(self, documents: list[set[str]]) -> None:
        self.global_vocab.register_codebase(self.codebase_id, documents)
        self._retire_legacy_vocabulary()

    async def _register_stored_vocabulary(self) -> None:
        """Recover this root's contribution without rewriting any vectors."""
        stored = await self._stored_token_sets()
        owned, unmarked = self._classify_notes((key, root) for key, root, _ in stored)
        # Only a local file can attribute a legacy group in a shared collection.
        claimed = {key for key in unmarked if self.note_store.locate(UUID(key))}
        owned.update(claimed)
        self._register_vocabulary([tokens for key, _, tokens in stored if key in owned])
        await self._mark_notes_root(claimed)

    async def _prepare_vocabulary_delta(self) -> bool:
        """Seed a missing root before subtracting any of its stored points.

        The old aggregate cannot be split by root. Even after another root
        retired it, the first edit or delete here must recover all siblings.
        A failed recovery must not establish a partial registration by delta.
        """
        try:
            if not self.global_vocab.get_codebase_doc_count(self.codebase_id):
                await self._register_stored_vocabulary()
            elif self.global_vocab.get_codebase_doc_count(NOTES_CODEBASE_ID):
                self._retire_legacy_vocabulary()
        except Exception as e:
            logger.warning(f"Could not restore the notes vocabulary before a change: {e}")
            return False
        return True

    async def _register_published_generation(self, generation: CollectionGeneration) -> None:
        """Register the notes contribution from a generation this process published.

        A migration rebuilds changed notes from their current source in the
        candidate but leaves the vocabulary alone, so a failed candidate can
        never change it. Once published, the generation is what is stored,
        and the single-note deltas that follow read it back as the registered
        state, so register its canonical points owned by this store, as
        index_all would. vector-core keeps returning the publishing binding,
        so a process-wide memo runs this once per root and generation. A failure
        is logged and the next operation retries.
        """
        key = generation.physical_name, self.codebase_id
        if not generation.migrated or key in _registered_generations:
            return
        try:
            await self._ensure_global_vocab()
            await self._register_stored_vocabulary()
        except Exception as e:
            logger.warning(
                f"Could not register the published notes generation "
                f"{generation.physical_name} with the vocabulary; retrying next operation: {e}"
            )
            return
        _registered_generations.add(key)

    def _update_vocabulary(
        self,
        added_tokens: list[set[str]],
        removed_tokens: list[set[str]],
        net_doc_change: int,
    ) -> bool:
        """Apply a notes vocabulary delta, logging rather than raising on failure.

        Returns whether the delta reached the database. Callers must not
        compensate for a delta that was never applied: inverting one that
        failed would subtract tokens and documents that were never added.

        A note write must not fail because the shared vocabulary database was
        busy: a missed delta degrades sparse ranking, while a raised error would
        lose the note. ``index_all`` re-registers the whole corpus and repairs
        any drift.
        """
        try:
            self.global_vocab.update_codebase_incremental(
                self.codebase_id,
                added_tokens=added_tokens,
                removed_tokens=removed_tokens,
                net_doc_change=net_doc_change,
            )
        except Exception as e:
            logger.warning(f"Failed to update the notes vocabulary contribution: {e}")
            return False
        return True

    async def _revert_vocabulary_update(
        self, note_id: UUID, registered: list[set[str]], previous: list[set[str]]
    ) -> None:
        """Make the contribution describe what a failed note write left stored.

        ``_index_note`` embeds everything before writing, then replaces the
        summary group and each chunk group in turn, and each group write
        restores its previous points when it fails. A failure before the first
        group write commits leaves the previous points intact. A later one
        leaves a mix: the new summary and leading chunks beside the old trailing
        ones, every new point plus orphaned old chunks if cleanup fails, or just
        the new points if publishing the hash fails. Whatever is stored is what
        the next write or delete reads back and retires, so read it back and
        register that. If it cannot be read, assume nothing was written, as is
        the case for a failed embed or a failure at the first Qdrant request.
        """
        try:
            stored = await self._indexed_token_sets(note_id)
        except Exception as e:
            logger.warning(
                f"Could not read note {note_id} back after a failed write; "
                f"restoring its previous vocabulary contribution: {e}"
            )
            stored = previous
        self._update_vocabulary(stored, registered, len(stored) - len(registered))

    async def _reconcile_unfinished_notes(
        self,
        unfinished: list[tuple[UUID, list[set[str]], bool]],
        previously_stored: set[str],
    ) -> None:
        """Make index_all's registration describe what its unfinished notes left stored.

        Pass 1 registers every source note's new token sets so pass 2 can
        vectorize them, but a note whose write raised, or that a cancelled pass
        interrupted or never reached, keeps whatever is stored: its old points,
        nothing, or a partial mix. A later ``index_note`` reads that back and
        retires it, so the contribution must hold the stored sets rather than
        the registered ones. All corrections go out as one delta.

        Each entry is ``(note_id, registered sets, whether pass 2 started it)``;
        ``previously_stored`` holds the IDs of notes with points before pass 2.
        A note pass 2 never started that had no points still has none, so it
        needs no read. A failed read falls back to that for a note that had no
        points. One that had points keeps its registered sets, since its old
        ones are unknown, and the next ``index_all`` repairs it.
        """
        added: list[set[str]] = []
        removed: list[set[str]] = []
        for note_id, registered, started in unfinished:
            had_points = str(note_id) in previously_stored
            stored: list[set[str]] = []
            if started or had_points:
                try:
                    stored = await self._indexed_token_sets(note_id)
                except Exception as e:
                    if had_points:
                        logger.warning(
                            f"Could not read unfinished note {note_id} back after "
                            f"index_all; its vocabulary contribution stays as registered: {e}"
                        )
                        continue
                    logger.warning(
                        f"Could not read unfinished note {note_id} back after "
                        f"index_all; assuming it stored nothing: {e}"
                    )
            added.extend(stored)
            removed.extend(registered)
        if removed:
            self._update_vocabulary(added, removed, len(added) - len(removed))

    async def index_note(self, note_id: UUID, *, retry_timeout: float | None = None) -> None:
        """Index one note into a compatible generation.

        ``retry_timeout`` bounds how long an embedding request is retried, which
        holds the collection lock. The default is meant for bulk indexing.
        """
        async with self.collection_operation():
            await self._index_one_note(note_id, retry_timeout=retry_timeout)

    async def index_source(self, note_id: UUID, *, retry_timeout: float | None = None) -> None:
        """Index a note that a new fact cites, unless its current text is indexed already.

        Later edits are found by comparing with this version.
        """
        async with self.collection_operation():
            payloads = await self.storage.scroll_points(
                self.collection_name,
                filter_conditions=[
                    FieldCondition(key="type", match=MatchValue(value="note")),
                    FieldCondition(key="note_id", match=MatchValue(value=str(note_id))),
                ],
                payload_fields=["note_hash"],
            )
            indexed = any(payload.get("note_hash") for payload in payloads)
            if not indexed or await self._edited_note_ids(
                [parse_note(self.note_store.read(note_id).content)]
            ):
                await self._index_one_note(note_id, retry_timeout=retry_timeout)

    async def _index_one_note(self, note_id: UUID, *, retry_timeout: float | None = None) -> None:
        """
        Index a single note using upsert-then-delete-orphans pattern.

        The note's stored token sets are swapped for its new ones in a single
        vocabulary delta before the note is vectorized, so terms it introduces
        reach its own sparse vectors and an edit never counts the note twice.
        A failed vocabulary write is logged and indexing continues; a failed
        note write makes the contribution match what was left stored.

        Data integrity: Uses upsert-then-delete-orphans to ensure notes remain
        searchable even if indexing partially fails. Old chunks are only deleted
        AFTER new chunks are successfully upserted.

        Args:
            note_id: Note UUID to index
            retry_timeout: See index_note()
        """
        await self._ensure_global_vocab()
        await self.ensure_collection()

        # Load note (category comes from path via read())
        note = self.note_store.read(note_id)
        parsed = parse_note(note.content)
        category = note.category  # Category from path

        parsed.path = note.path
        await self._mark_edited_sources([parsed])

        # Register the delta before _index_note vectorizes (invariant 1)
        added = self._note_token_sets(parsed)
        removed = await self._indexed_token_sets(note_id)
        applied = await self._prepare_vocabulary_delta() and self._update_vocabulary(
            added, removed, len(added) - len(removed)
        )

        try:
            # Index with category from path - returns new chunk count
            # Note: _index_note uses upsert, so existing chunks with same IDs are replaced
            new_chunk_count = await self._index_note(parsed, category, retry_timeout=retry_timeout)

            # Delete orphaned chunks (old chunks beyond new chunk count)
            # This is safe because new chunks are already upserted
            await self._delete_orphan_chunks(note_id, new_chunk_count)
            # A failed registration can leave new words out of otherwise valid
            # vectors. Keep the note searchable but pending for the next index.
            if applied:
                await self._complete_note_index(parsed, category)
        except BaseException:
            # Cancellation counts: like any failure it can land between the
            # group writes and leave a partially replaced note.
            if applied:
                await self._revert_vocabulary_update(note_id, added, removed)
            raise

    async def delete_note_index(self, note_id: UUID) -> None:
        """
        Remove a note from the index.

        The note's vocabulary documents are retired only once its points are
        gone. Subtracting after a failed delete would leave the note searchable
        while its terms had been written off.

        Args:
            note_id: Note UUID to remove
        """
        async with self.collection_operation():
            await self._delete_one_note(note_id)

    async def _delete_one_note(self, note_id: UUID) -> None:
        await self._ensure_global_vocab()
        try:
            stored = await self._indexed_token_sets(note_id)
        except _NoteOwnershipError:
            raise
        except Exception as e:
            if settings.collection_name:
                # A failed ownership read cannot authorize a shared deletion.
                raise
            # Deletion must proceed even if the stored text cannot be read; the
            # cost is a stale contribution that the next index_all repairs.
            logger.warning(
                f"Could not read note {note_id} back before deleting it from the "
                f"index; its vocabulary contribution is left in place: {e}"
            )
            stored = []
        registered = await self._prepare_vocabulary_delta()
        await self._delete_note_points(note_id)
        if stored and registered:
            self._update_vocabulary([], stored, -len(stored))

    async def _index_note(
        self,
        parsed: ParsedNote,
        category: str | None,
        *,
        replace: bool = False,
        retry_timeout: float | None = None,
    ) -> int:
        """Index a single parsed note with category from path.

        Everything is embedded before the first write. ``replace`` then deletes
        all points of the note first, so a failed embedding never costs any.

        Returns:
            Number of chunks indexed (for orphan cleanup)
        """
        # Note: Vocabulary should be updated before calling this method
        # via update_codebase_incremental() in index_note() or register_codebase() in index_all()

        # Generate chunks
        chunks = chunk_note(parsed, self.embedder)

        # Prepare texts for embedding
        texts = [c.content for c in chunks]

        # Add file-level summary
        summary = generate_note_summary(parsed)
        # Get embeddings
        embeddings = await self.embedder.embed_all(
            texts, role="document", retry_timeout=retry_timeout
        )

        # Prepare points
        points = []

        # File-level point - use category from path, not frontmatter
        file_points = await fragment_point(
            self.embedder,
            point_id=generate_point_id(f"note:{parsed.id}"),
            text=summary,
            sparse=self.global_vocab.vectorize_document(summary),
            vectorize=self.global_vocab.vectorize_document,
            retry_timeout=retry_timeout,
            payload={
                "type": "note",
                "note_id": str(parsed.id),
                "title": parsed.title,
                "tags": parsed.tags,
                "category": category,  # From path, not frontmatter
                "created": parsed.created.isoformat(),
                "modified": parsed.modified.isoformat(),
                "note_hash": "",
                "index_policy": "",
                "source_reindex_pending": True,
                "embedding_text": summary,
                NOTES_ROOT_KEY: self.notes_root,
            },
        )

        # Chunk points
        for i, chunk in enumerate(chunks):
            chunk_point = self._create_point(
                point_type="chunk",
                note_id=parsed.id,
                chunk_index=i,
                content=chunk.content,
                embedding=embeddings[i],
                payload={
                    "type": "chunk",
                    "note_id": str(parsed.id),
                    "title": parsed.title,
                    "chunk_index": i,
                    "section_title": chunk.section_title,
                    "start_line": chunk.start_line,
                    "end_line": chunk.end_line,
                    "start_char": chunk.start_char,
                    "end_char": chunk.end_char,
                    "content": chunk.content,
                    "tags": parsed.tags,
                    "category": category,  # From path, not frontmatter
                    "created": parsed.created.isoformat(),
                    "modified": parsed.modified.isoformat(),
                    NOTES_ROOT_KEY: self.notes_root,
                },
            )
            points.append(chunk_point)

        # Upsert
        if replace:
            await self._delete_note_points(parsed.id)
        await upsert_fragment_group(self.storage, self.collection_name, file_points)
        for point in points:
            await upsert_fragment_group(self.storage, self.collection_name, [point])
        logger.debug(f"Indexed note {parsed.id} with {len(chunks)} chunks")

        return len(chunks)

    async def _complete_note_index(self, parsed: ParsedNote, category: str | None) -> None:
        """Publish the current source hash only after writes and orphan cleanup succeed."""
        await self.storage.update_payload(
            self.collection_name,
            [
                FieldCondition(key="type", match=MatchValue(value="note")),
                FieldCondition(key="note_id", match=MatchValue(value=str(parsed.id))),
            ],
            {
                "note_hash": self._hash_note(parsed, category),
                "index_policy": self._index_policy(),
                "source_reindex_pending": False,
            },
        )

    def _create_point(
        self,
        point_type: str,
        note_id: UUID,
        chunk_index: int | None,
        content: str,
        embedding: list[float],
        payload: dict,
    ) -> PointStruct:
        """Create a Qdrant point with dense + sparse vectors."""
        # Generate deterministic key for point ID
        if chunk_index is not None:
            key = f"{point_type}:{note_id}:{chunk_index}"
        else:
            key = f"{point_type}:{note_id}"

        # Generate sparse vector using GlobalVocabulary
        sparse = self.global_vocab.vectorize_document(content)

        retained = (
            {"embedding_text_field": "content"}
            if payload.get("content") == content
            else {"embedding_text": content}
        )
        return create_hybrid_point_with_key(key, embedding, sparse, {**payload, **retained})

    async def _delete_note_points(self, note_id: UUID) -> None:
        """Delete all points for a note."""
        await self.storage.delete_by_filter(
            self.collection_name,
            field="note_id",
            value=str(note_id),
            conditions=[_NOTE_POINTS],
        )

    async def _delete_orphan_chunks(self, note_id: UUID, new_chunk_count: int) -> None:
        """Retire obsolete canonical chunks and their derived fragments together."""
        client = await self.storage.get_client()
        await client.delete(
            self.collection_name,
            points_selector=Filter(
                must=[
                    FieldCondition(key="note_id", match=MatchValue(value=str(note_id))),
                    FieldCondition(key="type", match=MatchValue(value="chunk")),
                    FieldCondition(key="chunk_index", range=Range(gte=new_chunk_count)),
                ]
            ),
            wait=True,
        )

    async def _stored_note_ids(self) -> tuple[set[str], set[str]]:
        """Stored note IDs and IDs reserved by other roots, without fetching vectors."""
        payloads = await self.storage.scroll_points(
            self.collection_name,
            filter_conditions=[_NOTE_POINTS],
            payload_fields=["note_id", NOTES_ROOT_KEY, FRAGMENT_KEY],
            max_results=0,
        )
        stored: set[str] = set()
        foreign: set[str] = set()
        for payload in payloads:
            if (note_id := payload.get("note_id")) and not is_derived_fragment(payload):
                stored.add(note_id)
                if (root := payload.get(NOTES_ROOT_KEY)) is not None and root != self.notes_root:
                    foreign.add(note_id)
        return stored - foreign, foreign

    async def _remove_vanished_notes(
        self, unseen: set[str], *, found_notes: bool, force: bool
    ) -> tuple[set[str], bool]:
        """Remove this store's notes whose markdown file is gone from the index.

        ``unseen`` holds the stored notes the source scan did not return. A
        note is gone only if no file under the notes directory is its own, so
        a note that fails to parse keeps its points. Nothing is removed when
        the directory cannot be fully read, or, unless forced, when it holds
        no notes at all: an unmounted or misconfigured directory must not
        empty the index.

        Pass 1 left every unseen note out of the vocabulary registration. A
        removed note needs no delta; this store's notes that keep their points
        are registered as stored, so a later delete or rewrite retires exactly
        what is there.

        Returns:
            The notes removed, and whether every vanished note this store
            owns was removed (False also when the directory could not be
            checked)
        """
        if not unseen:
            return set(), True
        try:
            on_disk = {str(note_id) for note_id in self.note_store.note_ids_on_disk()}
        except OSError as e:
            logger.warning(
                f"Could not scan {self.note_store.notes_dir} for deleted notes; "
                f"keeping every indexed note: {e}"
            )
            try:
                owned, _ = await self._owned_note_ids(unseen)
            except Exception as read_error:
                logger.warning(
                    f"Could not read which of {len(unseen)} unseen note(s) are this "
                    f"directory's; their vocabulary documents stay unregistered: {read_error}"
                )
            else:
                await self._register_retained_notes(owned)
            return set(), False
        # An unparseable file is under this directory, so its note is ours.
        unparsed = unseen & on_disk
        vanished, unmarked = await self._owned_note_ids(unseen - on_disk)
        if unmarked:
            logger.warning(
                f"Keeping {unmarked} deleted note(s) indexed before points named their notes "
                f"directory: the shared collection {self.logical_collection_name} may hold "
                "them for another directory"
            )
        removed: set[str] = set()
        if vanished and not found_notes and not force:
            logger.warning(
                f"No notes found in {self.note_store.notes_dir}; keeping the "
                f"{len(vanished)} indexed note(s) whose file is missing. "
                "A forced reindex removes them."
            )
            await self._register_retained_notes(unparsed | vanished)
            return removed, False
        for note_id in vanished:
            try:
                await self._delete_note_points(UUID(note_id))
                removed.add(note_id)
            except Exception as e:
                logger.error(f"Failed to remove deleted note {note_id} from the index: {e}")
        if vanished:
            logger.info(f"Removed {len(removed)}/{len(vanished)} deleted notes from the index")
        if removed and self._get_integrity is not None:
            try:
                for note_id in removed:
                    self._get_integrity().mark_note_deleted(UUID(note_id))
            except Exception as e:
                logger.warning(f"Could not mark the facts that cite deleted notes: {e}")
        await self._register_retained_notes(unparsed | (vanished - removed))
        return removed, removed == vanished

    async def _register_retained_notes(self, note_ids: set[str]) -> None:
        """Add the stored documents of this store's unseen notes to the contribution.

        A failed read or write is logged, leaving the contribution to the
        source notes as pass 1 registered it.
        """
        if not note_ids:
            return
        try:
            stored = await self._stored_token_sets(
                FieldCondition(key="note_id", match=MatchAny(any=sorted(note_ids)))
            )
        except Exception as e:
            logger.warning(
                f"Could not read {len(note_ids)} retained note(s) back; "
                f"their vocabulary documents stay unregistered: {e}"
            )
            return
        added = [tokens for _, _, tokens in stored]
        if added:
            self._update_vocabulary(added, [], len(added))

    async def _owned_note_ids(self, note_ids: set[str]) -> tuple[set[str], int]:
        """The notes among ``note_ids`` whose stored points this notes directory wrote.

        Each point names the directory that wrote it in ``notes_root``.
        Unmarked points predate the marker: in a collection dedicated to this
        directory they are its own, but a shared collection
        (``VECTOR_COLLECTION_NAME``) may hold them for another directory, so
        they are not.

        Returns:
            The owned notes, and how many unmarked notes a shared collection
            could not attribute
        """
        if not note_ids:
            return set(), 0
        payloads = await self.storage.scroll_points(
            self.collection_name,
            filter_conditions=[
                FieldCondition(key="note_id", match=MatchAny(any=sorted(note_ids))),
                _NOTE_POINTS,
            ],
            payload_fields=["note_id", NOTES_ROOT_KEY, FRAGMENT_KEY],
            max_results=0,
        )
        owned, unmarked = self._classify_notes(
            (payload["note_id"], payload.get(NOTES_ROOT_KEY))
            for payload in payloads
            if not is_derived_fragment(payload)
        )
        return owned, len(unmarked)

    def _classify_notes(
        self, points: Iterable[tuple[str, str | None]]
    ) -> tuple[set[str], set[str]]:
        """Return owned and unattributed groups. A foreign marker excludes the whole UUID."""
        roots: dict[str, set[str]] = {}
        for note_id, root in points:
            markers = roots.setdefault(note_id, set())
            if root is not None:
                markers.add(root)
        dedicated = not settings.collection_name
        owned: set[str] = set()
        unmarked: set[str] = set()
        for note_id, marked in roots.items():
            if marked == {self.notes_root} or (not marked and dedicated):
                owned.add(note_id)
            elif not marked:
                unmarked.add(note_id)
        return owned, unmarked

    async def _mark_notes_root(self, note_ids: set[str]) -> None:
        """Stamp the notes directory marker on source notes indexed before it existed.

        An unchanged note is not rewritten, and a shared collection removes a
        vanished note only by its marker. A failure is logged and the next
        pass retries.
        """
        if not note_ids:
            return
        try:
            client = await self.storage.get_client()
            await client.set_payload(
                self.collection_name,
                payload={NOTES_ROOT_KEY: self.notes_root},
                points=Filter(
                    must=[
                        FieldCondition(key="note_id", match=MatchAny(any=sorted(note_ids))),
                        _NOTE_POINTS,
                        IsEmptyCondition(is_empty=PayloadField(key=NOTES_ROOT_KEY)),
                    ]
                ),
                wait=True,
            )
        except Exception as e:
            logger.warning(f"Could not mark indexed notes with their notes directory: {e}")

    async def _mark_edited_sources(self, notes: list[ParsedNote]) -> None:
        """Mark the facts that cite notes whose text changed since they were last indexed.

        This finds edits made outside the tools, before their old hash is replaced.
        A fact added or verified since the file changed is based on the new text.
        A note that is back after its deletion needs a review as well.
        """
        if self._get_integrity is None or not notes:
            return
        from mcp_notes.facts import SourceStatus, SourceType, set_source_status  # noqa: PLC0415

        try:
            store = self._get_integrity().fact_store
            by_id = {note.id: note for note in notes}
            only = notes[0].id if len(notes) == 1 else None
            cited = [
                (fact, source, by_id[source.source_id])
                for fact in store.get_facts_by_source(SourceType.NOTE, only)
                for source in fact.sources
                if source.source_type == SourceType.NOTE and source.source_id in by_id
            ]
            if not cited:
                return
            edited = await self._edited_note_ids(list({n.id: n for _, _, n in cited}.values()))
            for fact, source, note in cited:
                if source.status == SourceStatus.ACTIVE and note.id in edited:
                    # Unlike mtime, ctime also shows when an older file was moved here.
                    changed = note.path.stat().st_ctime if note.path else math.inf
                    stale = (source.verified_at or fact.created).timestamp() < changed
                else:
                    stale = source.status == SourceStatus.DELETED
                if stale:
                    set_source_status(store, fact.id, SourceStatus.MODIFIED, note.id)
        except Exception as e:
            logger.warning(f"Could not mark the facts that cite edited notes: {e}")

    async def _edited_note_ids(self, notes: list[ParsedNote]) -> set[UUID]:
        """The notes whose body is not the one that was indexed, whatever else changed."""
        payloads = await self.storage.scroll_points(
            self.collection_name,
            filter_conditions=[
                FieldCondition(key="type", match=MatchValue(value="note")),
                FieldCondition(key="note_id", match=MatchAny(any=[str(note.id) for note in notes])),
            ],
            payload_fields=[
                *("note_id", "title", "tags", "category", "note_hash", "index_policy"),
                FRAGMENT_KEY,
            ],
            max_results=0,
        )
        stored = {p["note_id"]: p for p in payloads if not is_derived_fragment(p)}
        edited = set()
        for note in notes:
            old = stored.get(str(note.id), {})
            # The body is not stored as such. With the old metadata, it has the old hash.
            if (
                old.get("note_hash")
                and str(old.get("index_policy")).startswith(f"{NOTE_INDEX_VERSION}:")
                and old["note_hash"]
                != self._note_hash(old["title"], note.body, old["tags"], old["category"])
            ):
                edited.add(note.id)
        return edited

    async def _get_indexed_hashes(self) -> dict[str, str]:
        """Get map of note_id -> hash for indexed notes."""
        try:
            points = await self.storage.scroll_points(
                self.collection_name,
                filter_conditions=[
                    FieldCondition(key="type", match=MatchValue(value="note")),
                ],
                payload_fields=[
                    "note_id",
                    "note_hash",
                    "embedding_text_source",
                    "index_policy",
                    "embedding_fragment",
                    "source_reindex_pending",
                ],
            )

            return {
                p["note_id"]: (
                    ""
                    if (
                        p.get("embedding_text_source") == "legacy-note-metadata"
                        or p.get("source_reindex_pending") is True
                        or p.get("index_policy") != self._index_policy()
                    )
                    else p.get("note_hash", "")
                )
                for p in points
                if p.get("note_id") and not is_derived_fragment(p)
            }
        except Exception as e:
            logger.debug(f"Could not retrieve indexed hashes (collection may not exist): {e}")
            return {}

    def _hash_note(self, parsed: ParsedNote, category: str | None) -> str:
        """Generate hash of note content including category from path."""
        return self._note_hash(parsed.title, parsed.body, parsed.tags, category)

    @staticmethod
    def _note_hash(title: str, body: str, tags: list[str], category: str | None) -> str:
        content = f"{NOTE_INDEX_VERSION}:{title}:{body}:{','.join(tags)}:{category}"
        return hashlib.sha256(content.encode()).hexdigest()[:16]

    @staticmethod
    def _index_policy() -> str:
        return f"{NOTE_INDEX_VERSION}:{settings.max_chunk_chars}:{settings.section_overlap_chars}"

    async def get_status(self) -> IndexStatus:
        """Report status for the compatible physical generation.

        A read: once this indexer is bound it does not wait for a mutation in
        progress (read_operation()).
        """
        async with self.read_operation():
            return await self._get_status()

    async def _get_status(self) -> IndexStatus:
        """Get current index status."""
        total_notes = self.note_store.count()

        indexed: dict[str, str] = {}
        try:
            indexed = await self._get_indexed_hashes()
            indexed_notes = sum(bool(note_hash) for note_hash in indexed.values())
        except Exception as e:
            logger.debug(f"Could not get indexed count: {e}")
            indexed_notes = 0

        # Check if collection exists
        try:
            exists = await self.storage.collection_exists(self.collection_name)
        except Exception as e:
            logger.debug(f"Could not check collection existence: {e}")
            exists = False

        return IndexStatus(
            total_notes=total_notes,
            indexed_notes=indexed_notes,
            last_indexed=None,  # Would need to track this
            index_healthy=exists and indexed_notes > 0 and indexed_notes == len(indexed),
        )

    async def close(self) -> None:
        """Close connections safely."""
        if self.storage is not None:
            await self.storage.close()
        if self.embedder is not None:
            await self.embedder.close()
