"""Knowledge searches roll up real fragments and hydrate canonical display fields."""

from unittest.mock import AsyncMock, MagicMock
from uuid import uuid4

import pytest
from qdrant_client import AsyncQdrantClient
from qdrant_client.models import PointStruct
from vector_core import EmbeddingClient, QdrantStorage, generate_point_id
from vector_core.embeddings.client import CircuitBreakerOpenError
from vector_core.embeddings.sparse import SparseVector
from vector_core.storage.embedding_fragments import fragment_point, upsert_fragment_group
from vector_core.storage.hybrid import SearchResult as HybridResult

from mcp_notes.ops import Deps
from mcp_notes.ops.search import search_notes
from mcp_notes.search.engine import NoteSearchEngine
from mcp_notes.storage.filesystem import NoteStore


def entity_source(entity_type, entity_id, body):
    payload = {"type": entity_type, f"{entity_type}_id": str(entity_id)}
    if entity_type == "fact":
        payload.update(
            subject="Alice",
            predicate="references",
            object="Complete canonical object",
            context=body,
            subject_type="person",
            object_type="document",
        )
        return payload, f"Alice references Complete canonical object {body}"
    payload.update(term="TERM", expansion="Complete canonical expansion", definition=body)
    return payload, f"TERM Complete canonical expansion {body}"


@pytest.mark.parametrize("entity_type", ["fact", "glossary"])
@pytest.mark.parametrize("degraded", [False, True])
@pytest.mark.parametrize("mixed", [False, True])
async def test_filtered_tail_fragments_preserve_distinct_entities_and_display_fields(
    tmp_path, monkeypatch, entity_type, degraded, mixed
):
    storage = QdrantStorage(url="http://isolated.invalid", embedding_dim=2)
    storage._client = AsyncQdrantClient(location=":memory:")
    embedder = EmbeddingClient(
        model="isolated",
        dim=2,
        profile="raw",
        max_text_chars=128,
        max_input_bytes=0,
        max_input_tokens=None,
        tokenizer_path=None,
        cache_path=tmp_path / "embeddings.db",
        limiter_dir=tmp_path / "locks",
    )
    embedder._embed_prepared_batch = AsyncMock(
        side_effect=lambda texts: [
            [1.0, 0.0] if "TAIL_MARKER" in text else [0.0, 1.0] for text in texts
        ]
    )
    collection = "filtered_knowledge_fragments"
    heavy_id, other_id = uuid4(), uuid4()
    opening = "Canonical definition opening. "
    heavy_body = opening + "ordinary prefix " * 1000 + "TAIL_MARKER filler " * 1000
    vocab = MagicMock()
    vocab.get_codebase_doc_count.return_value = 1
    vocab.vectorize_query.return_value = SparseVector(indices=[42], values=[1.0])
    engine = NoteSearchEngine(MagicMock(base_dir=tmp_path), storage, embedder, vocab)
    engine._collection_name = collection

    async def ready(engine):
        return collection

    monkeypatch.setattr(NoteSearchEngine, "_ready_collection", ready)
    try:
        await storage.create_collection(collection, dense_dim=2)
        other_type = ("glossary" if entity_type == "fact" else "fact") if mixed else entity_type
        for entity_id, body in [(heavy_id, heavy_body), (other_id, "TAIL_MARKER other entity")]:
            current_type = entity_type if entity_id == heavy_id else other_type
            payload, text = entity_source(current_type, entity_id, body)
            points = await fragment_point(
                embedder,
                point_id=generate_point_id(f"{current_type}:{entity_id}"),
                payload=payload,
                text=text,
                sparse=SparseVector(indices=[42], values=[1.0]),
                vectorize=lambda text: SparseVector(
                    indices=[42] if "TAIL_MARKER" in text else [],
                    values=[10.0] if "TAIL_MARKER" in text else [],
                ),
            )
            if entity_id == heavy_id:
                assert len(points) > 26
                assert all(
                    "object" not in p.payload and "context" not in p.payload
                    if entity_type == "fact"
                    else "expansion" not in p.payload and "definition" not in p.payload
                    for p in points[1:]
                )
            await upsert_fragment_group(storage, collection, points)

        if degraded:
            embedder.embed_single_cached = AsyncMock(
                side_effect=CircuitBreakerOpenError("isolated", retry_after=1.0)
            )
        client = await storage.get_client()
        client.retrieve = AsyncMock(wraps=client.retrieve)
        results = await engine.search(
            "TAIL_MARKER", mode="both", type_filter="all" if mixed else entity_type, limit=2
        )
        assert {result.note.id for result in results} == {heavy_id, other_id}
        assert len(results) == 2
        assert {result.note.id: result.result_type for result in results} == {
            heavy_id: entity_type,
            other_id: other_type,
        }
        assert results.degraded == degraded
        heavy = next(result for result in results if result.note.id == heavy_id)
        assert any("TAIL_MARKER" in highlight for highlight in heavy.highlights)
        if entity_type == "fact":
            assert heavy.note.title == "[Fact] Alice references Complete canonical object"
            assert "Complete canonical object" in heavy.note.excerpt
            assert opening.strip() in heavy.note.excerpt
        else:
            assert "Complete canonical expansion" in heavy.note.excerpt
            assert opening.strip() in heavy.note.excerpt
        client.retrieve.assert_awaited_once()
        assert client.retrieve.await_args.kwargs["ids"] == [
            generate_point_id(f"{entity_type}:{heavy_id}")
        ]
    finally:
        await storage.close()
        await embedder.close()


@pytest.fixture
async def isolated_entity_engine(tmp_path, monkeypatch):
    storage = QdrantStorage(url="http://127.0.0.1:1", embedding_dim=2)
    storage._client = AsyncQdrantClient(location=":memory:")
    embedder = EmbeddingClient(
        model="isolated",
        dim=2,
        profile="raw",
        max_text_chars=128,
        max_input_bytes=0,
        max_input_tokens=None,
        tokenizer_path=None,
        cache_path=tmp_path / "embeddings.db",
        limiter_dir=tmp_path / "locks",
    )
    embedder._embed_prepared_batch = AsyncMock(
        side_effect=lambda texts: [[1.0, 0.0] for text in texts]
    )
    vocab = MagicMock()
    vocab.get_codebase_doc_count.return_value = 1
    vocab.vectorize_query.return_value = SparseVector(indices=[42], values=[1.0])
    engine = NoteSearchEngine(MagicMock(base_dir=tmp_path), storage, embedder, vocab)
    collection = "isolated_entity_fragments"

    async def ready(engine):
        return collection

    monkeypatch.setattr(NoteSearchEngine, "_ready_collection", ready)
    try:
        await storage.create_collection(collection, dense_dim=2)
        yield engine, storage, embedder, collection
    finally:
        await storage.close()
        await embedder.close()


async def test_mixed_markerless_legacy_entities_survive_sparse_fallback(isolated_entity_engine):
    engine, storage, embedder, collection = isolated_entity_engine
    client = await storage.get_client()
    expected = {}
    points = []
    for entity_type in ("fact", "glossary"):
        entity_id = uuid4()
        payload, text = entity_source(entity_type, entity_id, "TAIL_MARKER legacy body")
        assert "embedding_fragment" not in payload
        expected[entity_id] = entity_type
        points.append(
            PointStruct(
                id=generate_point_id(f"{entity_type}:{entity_id}"),
                payload={**payload, "embedding_text": text},
                vector={"dense": [1.0, 0.0], "sparse": {"indices": [42], "values": [1.0]}},
            )
        )
    await client.upsert(collection, points=points)
    embedder.embed_single_cached = AsyncMock(
        side_effect=CircuitBreakerOpenError("isolated", retry_after=1.0)
    )
    client.retrieve = AsyncMock(wraps=client.retrieve)
    results = await engine.search("TAIL_MARKER", mode="both", type_filter="all", limit=2)
    assert len(results) == 2
    assert {result.note.id: result.result_type for result in results} == expected
    assert results.degraded
    assert all("Complete canonical" in result.note.excerpt for result in results)
    assert all(any("TAIL_MARKER" in text for text in result.highlights) for result in results)
    client.retrieve.assert_not_awaited()


@pytest.mark.parametrize("mode", ["note", "chunk"])
async def test_filter_only_limit_counts_valid_records_of_type(isolated_entity_engine, mode):
    engine, storage, _, collection = isolated_entity_engine
    client = await storage.get_client()
    target = uuid4()
    rows = [(kind, note_id) for note_id in ("invalid", str(target)) for kind in ("note", "chunk")]
    await client.upsert(
        collection,
        points=[
            PointStruct(id=i, payload={"type": kind, "note_id": note_id}, vector={"dense": [1, 0]})
            for i, (kind, note_id) in enumerate(rows)
        ],
    )
    results = await engine.search("", mode=mode, limit=1)
    assert [(hit.note.id, hit.result_type) for hit in results] == [(target, mode)]


@pytest.mark.parametrize(
    ("query", "mode"),
    [("tag:red", "both"), ("title:match", "both"), ("word", "note"), ("word title:match", "both")],
)
async def test_malformed_notes_do_not_hide_later_matches(isolated_entity_engine, query, mode):
    engine, storage, _, collection = isolated_entity_engine
    client = await storage.get_client()
    target = uuid4()
    payload = {"type": "note", "title": "Match", "tags": ["red"]}
    rows = [
        {"note_id": 23},
        {"note_id": str(uuid4()), "tags": "red"},
        {"note_id": str(uuid4()), "title": None},
        {"note_id": str(uuid4()), "content": 1},
        {"note_id": str(uuid4()), "created": 1},
        {"note_id": str(target)},
    ]
    await client.upsert(
        collection,
        points=[
            PointStruct(id=i, payload={**payload, **row}, vector={"dense": [1, 0]})
            for i, row in enumerate(rows, 1)
        ],
    )
    results = await engine.search(query, mode=mode, limit=1)
    assert [hit.note.id for hit in results] == [target]


@pytest.mark.parametrize("orphan", [False, True])
async def test_note_fragment_requires_a_matching_owner(isolated_entity_engine, tmp_path, orphan):
    engine, storage, embedder, collection = isolated_entity_engine
    store = NoteStore(tmp_path / "local")
    note = store.create("Local", "body")
    points = await fragment_point(
        embedder,
        point_id=generate_point_id(f"note:{note.id}"),
        payload={"type": "note", "note_id": str(note.id), "title": "Other", "notes_root": "other"},
        text="ordinary prefix " * 20 + "TAIL_MARKER",
        sparse=SparseVector(indices=[], values=[]),
        vectorize=lambda text: SparseVector(indices=[42], values=[1.0]),
    )
    client = await storage.get_client()
    await client.upsert(collection, points=points[1:] if orphan else points)
    embedder.embed_single_cached = AsyncMock(
        side_effect=CircuitBreakerOpenError("isolated", retry_after=1.0)
    )
    deps = Deps(get_store=lambda: store, get_search=AsyncMock(return_value=engine))
    hits = (await search_notes("word", deps=deps))["results"]
    assert len(hits) == 1 and hits[0]["title"] == "Other" and hits[0]["path"] is None
    assert (await search_notes("word", files=True, deps=deps))["results"] == []


@pytest.mark.parametrize("degraded", [False, True])
async def test_default_search_groups_summary_fragments_without_starving_distinct_sources(
    isolated_entity_engine, degraded
):
    engine, storage, embedder, collection = isolated_entity_engine
    note_id, legacy_id = uuid4(), uuid4()
    summary = await fragment_point(
        embedder,
        point_id=generate_point_id(f"note:{note_id}"),
        payload={"type": "note", "note_id": str(note_id), "title": "Large summary"},
        text="TAIL_MARKER summary " * 400,
        sparse=SparseVector(indices=[42], values=[10.0]),
        vectorize=lambda text: SparseVector(indices=[42], values=[10.0]),
    )
    assert len(summary) > max(4 * 3, 4 + 20)
    await upsert_fragment_group(storage, collection, summary)
    chunk = await fragment_point(
        embedder,
        point_id=generate_point_id(f"chunk:{note_id}:0"),
        payload={"type": "chunk", "note_id": str(note_id), "title": "Distinct chunk"},
        text="TAIL_MARKER distinct body",
        sparse=SparseVector(indices=[42], values=[1.0]),
    )
    await upsert_fragment_group(storage, collection, chunk)
    client = await storage.get_client()
    await client.upsert(
        collection,
        points=[
            PointStruct(
                id=generate_point_id(f"{kind}:{legacy_id}"),
                payload={
                    "type": kind,
                    "note_id": str(legacy_id),
                    "title": f"Legacy {kind}",
                    "content": "TAIL_MARKER retained legacy source",
                },
                vector={"dense": [1.0, 0.0], "sparse": {"indices": [42], "values": [1.0]}},
            )
            for kind in ("note", "chunk")
        ],
    )
    if degraded:
        embedder.embed_single_cached = AsyncMock(
            side_effect=CircuitBreakerOpenError("isolated", retry_after=1.0)
        )
    results = await engine.search("TAIL_MARKER", limit=4)
    # The passage of each note stands in for its summary.
    assert len(results) == 2
    assert {(result.note.id, result.result_type) for result in results} == {
        (note_id, "chunk"),
        (legacy_id, "chunk"),
    }
    assert results.degraded == degraded
    assert all(any("TAIL_MARKER" in text for text in result.highlights) for result in results)


@pytest.mark.parametrize("entity_type", ["fact", "glossary"])
async def test_entity_hydration_preserves_winning_fragment_evidence(
    isolated_entity_engine, entity_type
):
    engine, storage, embedder, collection = isolated_entity_engine
    entity_id = uuid4()
    payload, text = entity_source(entity_type, entity_id, "ordinary prefix " * 20 + "TAIL_MARKER")
    points = await fragment_point(
        embedder,
        point_id=generate_point_id(f"{entity_type}:{entity_id}"),
        payload=payload,
        text=text,
        sparse=SparseVector(indices=[], values=[]),
        vectorize=lambda text: SparseVector(indices=[], values=[]),
    )
    await upsert_fragment_group(storage, collection, points)
    child = points[-1]
    assert child.payload["embedding_fragment"]["index"] > 0
    winner = HybridResult(id=child.id, score=1.0, payload=child.payload)
    hydrated = (await engine._entity_display_payloads(collection, [winner]))[child.id]
    assert hydrated["embedding_fragment"] == child.payload["embedding_fragment"]
    assert hydrated["content"] == child.payload["content"]
    assert "TAIL_MARKER" in hydrated["content"]
    display_key = "object" if entity_type == "fact" else "expansion"
    assert hydrated[display_key] == payload[display_key]


@pytest.mark.parametrize("entity_type", ["fact", "glossary"])
@pytest.mark.parametrize("mismatch", ["source_hash", "type", "entity_id"])
async def test_mixed_search_rejects_stale_canonical_lineage(
    isolated_entity_engine, entity_type, mismatch
):
    engine, storage, embedder, collection = isolated_entity_engine
    entity_id = uuid4()
    payload, text = entity_source(entity_type, entity_id, "ordinary prefix " * 20 + "TAIL_MARKER")
    points = await fragment_point(
        embedder,
        point_id=generate_point_id(f"{entity_type}:{entity_id}"),
        payload=payload,
        text=text,
        sparse=SparseVector(indices=[], values=[]),
        vectorize=lambda text: SparseVector(
            indices=[42] if "TAIL_MARKER" in text else [],
            values=[1.0] if "TAIL_MARKER" in text else [],
        ),
    )
    assert len(points) > 1
    assert "TAIL_MARKER" in points[-1].payload["content"]
    await upsert_fragment_group(storage, collection, points)
    client = await storage.get_client()
    canonical = dict(points[0].payload)
    if mismatch == "source_hash":
        canonical["embedding_fragment"] = {
            **canonical["embedding_fragment"],
            "source_hash": "0" * 64,
        }
    elif mismatch == "type":
        canonical["type"] = "glossary" if entity_type == "fact" else "fact"
    else:
        canonical[f"{entity_type}_id"] = str(uuid4())
    await client.upsert(collection, points=[points[0].model_copy(update={"payload": canonical})])
    embedder.embed_single_cached = AsyncMock(
        side_effect=CircuitBreakerOpenError("isolated", retry_after=1.0)
    )
    with pytest.raises(ValueError, match="(?i)(lineage|canonical|source|identity)"):
        await engine.search("TAIL_MARKER", mode="both", type_filter="all", limit=1)
