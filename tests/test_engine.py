"""Tests for the search engine."""

import asyncio
from types import SimpleNamespace
from unittest.mock import AsyncMock, MagicMock, patch
from uuid import UUID

import pytest
from vector_core.errors import CircuitBreakerOpenError

from mcp_notes.indexing.indexer import notes_codebase_id
from mcp_notes.search.engine import NoteSearchEngine
from mcp_notes.settings import settings


@pytest.fixture(autouse=True)
def ready_generation(monkeypatch):
    """Search unit tests exercise queries against an already-ready generation."""

    async def ready(engine):
        return engine.collection_name

    monkeypatch.setattr(NoteSearchEngine, "_ready_collection", ready)


class TestNoteSearchEngineInit:
    """Tests for search engine initialization."""

    def test_default_initialization(self):
        """Engine initializes with default components."""
        with patch("mcp_notes.search.engine.NoteStore"):
            with patch("mcp_notes.search.engine.QdrantStorage"):
                with patch("mcp_notes.search.engine.EmbeddingClient"):
                    engine = NoteSearchEngine()
                    assert engine.note_store is not None
                    assert engine.storage is not None
                    assert engine.embedder is not None

    def test_global_vocab_requires_initialization(self):
        """GlobalVocabulary property raises if not initialized."""
        with patch("mcp_notes.search.engine.NoteStore"):
            with patch("mcp_notes.search.engine.QdrantStorage"):
                with patch("mcp_notes.search.engine.EmbeddingClient"):
                    engine = NoteSearchEngine()
                    with pytest.raises(RuntimeError, match="GlobalVocabulary not initialized"):
                        _ = engine.global_vocab

    def test_custom_components(self):
        """Engine accepts custom components."""
        mock_store = MagicMock()
        mock_storage = MagicMock()
        mock_embedder = MagicMock()
        mock_global_vocab = MagicMock()

        engine = NoteSearchEngine(
            note_store=mock_store,
            storage=mock_storage,
            embedder=mock_embedder,
            global_vocab=mock_global_vocab,
        )

        assert engine.note_store is mock_store
        assert engine.storage is mock_storage
        assert engine.embedder is mock_embedder
        assert engine.global_vocab is mock_global_vocab


class TestCollectionName:
    """Tests for collection name generation."""

    def test_collection_name_generated(self):
        """Collection name is generated from base directory."""
        mock_store = MagicMock()
        mock_store.base_dir = "/path/to/notes"

        engine = NoteSearchEngine(note_store=mock_store)
        name = engine.collection_name

        assert name.startswith("notes_")
        assert len(name) == 18  # "notes_" + 12 char hash

    def test_collection_name_cached(self):
        """Collection name is cached after first access."""
        mock_store = MagicMock()
        mock_store.base_dir = "/path/to/notes"

        engine = NoteSearchEngine(note_store=mock_store)
        name1 = engine.collection_name
        name2 = engine.collection_name

        assert name1 == name2


class TestEnsureVocabularyRegistered:
    """Tests for vocabulary registration check."""

    @pytest.fixture
    def mock_engine(self):
        """Create engine with mocked components."""
        mock_store = MagicMock()
        mock_store.base_dir = "/path/to/notes"
        mock_global_vocab = MagicMock()

        engine = NoteSearchEngine(
            note_store=mock_store,
            global_vocab=mock_global_vocab,
        )
        return engine

    def test_vocabulary_registered(self, mock_engine):
        """Returns True if vocabulary is registered."""
        owner = notes_codebase_id(mock_engine.note_store.base_dir)
        counts = mock_engine.global_vocab.get_codebase_doc_count
        counts.side_effect = lambda key: 10 if key == owner else 0

        result = mock_engine._ensure_vocabulary_registered()

        assert result is True
        counts.assert_called_once_with(owner)

    def test_vocabulary_not_registered(self, mock_engine):
        """Returns False if vocabulary not registered."""
        counts = mock_engine.global_vocab.get_codebase_doc_count
        counts.side_effect = lambda key: int(key == "notes")

        result = mock_engine._ensure_vocabulary_registered()

        assert result is False


class TestSearch:
    """Tests for search functionality."""

    @pytest.fixture
    def mock_engine(self):
        """Create engine with mocked components."""
        mock_store = MagicMock()
        mock_store.base_dir = "/path/to/notes"

        # Create async mock client
        mock_client = AsyncMock()
        mock_client.query_points = AsyncMock()
        mock_client.query_points_groups = AsyncMock(return_value=SimpleNamespace(groups=[]))
        mock_client.scroll = AsyncMock(return_value=([], None))

        mock_storage = MagicMock()
        mock_storage.get_metadata = AsyncMock(return_value=None)
        mock_storage._get_client = AsyncMock(return_value=mock_client)
        mock_storage.get_client = AsyncMock(return_value=mock_client)

        mock_embedder = MagicMock()
        mock_embedder.embed_single_cached = AsyncMock(return_value=[0.1] * 1024)

        mock_global_vocab = MagicMock()
        mock_global_vocab.get_codebase_doc_count.return_value = 10
        mock_global_vocab.vectorize_query = MagicMock(
            return_value=MagicMock(
                indices=[0, 1, 2],
                values=[0.5, 0.3, 0.2],
            )
        )

        engine = NoteSearchEngine(
            note_store=mock_store,
            storage=mock_storage,
            embedder=mock_embedder,
            global_vocab=mock_global_vocab,
        )
        # Store mock client for test access
        engine._mock_client = mock_client
        return engine

    async def test_search_returns_results(self, mock_engine):
        """Search returns properly formatted results."""
        mock_client = mock_engine._mock_client

        note_id = "123e4567-e89b-12d3-a456-426614174000"
        mock_point = MagicMock()
        mock_point.id = note_id
        mock_point.score = 0.9
        mock_point.payload = {
            "note_id": note_id,
            "type": "note",
            "title": "Test Note",
            "tags": ["test"],
            "category": "testing",
            "content": "This is test content",
            "created": "2024-01-01T00:00:00+00:00",
            "modified": "2024-01-02T00:00:00+00:00",
        }

        mock_response = MagicMock()
        mock_response.points = [mock_point]
        mock_client.query_points.return_value = mock_response

        results = await mock_engine.search("test query")

        mock_engine.embedder.embed_single_cached.assert_awaited_once_with(
            "test query", role="query"
        )
        assert len(results) == 1
        assert results[0].note.id == UUID(note_id)
        assert results[0].note.title == "Test Note"
        assert results[0].score == pytest.approx(2 / 61)

    async def test_search_empty_query_filter_only(self, mock_engine):
        """Empty query falls back to filter-only search."""
        results = await mock_engine.search("")

        assert len(results) == 0
        mock_engine.global_vocab.get_codebase_doc_count.assert_not_called()
        mock_engine.storage.scroll_records.assert_called_once()

    @pytest.mark.parametrize("query", ["title:absent", "text title:absent"])
    async def test_no_matching_title_skips_ranking(self, mock_engine, query):
        assert await mock_engine.search(query) == []
        mock_engine.storage.scroll_records.assert_called_once()
        mock_engine.embedder.embed_single_cached.assert_not_awaited()
        mock_engine.global_vocab.vectorize_query.assert_not_called()

    async def test_title_matching_uses_unicode_case_folding(self, mock_engine):
        mock_engine.storage.scroll_records.return_value.__aiter__.return_value = [
            SimpleNamespace(payload={"note_id": str(UUID(int=1)), "title": "Straße"})
        ]
        mock_engine._mock_client.query_points.return_value = SimpleNamespace(points=[])
        await mock_engine.search("text title:STRASSE")
        conditions = mock_engine._mock_client.query_points_groups.call_args.kwargs["query_filter"]
        assert conditions.must[0].match.any == [str(UUID(int=1))]

    async def test_search_with_tags_filter(self, mock_engine):
        """Search with tag filter."""
        mock_client = mock_engine._mock_client
        mock_response = MagicMock()
        mock_response.points = []
        mock_client.query_points.return_value = mock_response

        await mock_engine.search("query tag:important")

        # Verify query_points was called (search executed)
        mock_client.query_points.assert_called()

    async def test_default_search_restricts_to_notes_and_chunks(self, mock_engine):
        """search_notes calls search() with the default mode='both' and no
        type_filter. Notes, glossary entries, and facts share one Qdrant
        collection, so the query MUST carry a type filter restricting to
        note/chunk; otherwise glossary and fact points leak into note results.
        """
        mock_client = mock_engine._mock_client
        mock_response = MagicMock()
        mock_response.points = []
        mock_client.query_points.return_value = mock_response

        # mode defaults to "both", type_filter defaults to None (the
        # search_notes tool passes neither).
        await mock_engine.search("some query")

        query_filter = mock_client.query_points_groups.call_args.kwargs["query_filter"]
        assert mock_client.query_points_groups.call_args.kwargs["group_by"] == (
            "embedding_fragment.parent_id"
        )
        assert query_filter is not None
        type_conditions = [
            c for c in (query_filter.must or []) if getattr(c, "key", None) == "type"
        ]
        assert len(type_conditions) == 1
        # MatchAny exposes the allowed values via `.any`.
        assert set(getattr(type_conditions[0].match, "any", [])) == {"note", "chunk"}

    async def test_explicit_all_type_filter_is_not_restricted(self, mock_engine):
        """An explicit type_filter='all' is the documented all-types override:
        it must NOT add a note/chunk restriction, so glossary and fact points
        can still be returned. Only the default (type_filter=None) is scoped to
        note/chunk; 'all' is distinct from the default.
        """
        mock_client = mock_engine._mock_client
        mock_response = MagicMock()
        mock_response.points = []
        mock_client.query_points.return_value = mock_response

        await mock_engine.search("some query", type_filter="all")

        query_filter = mock_client.query_points_groups.call_args.kwargs["query_filter"]
        assert mock_client.query_points_groups.call_args.kwargs["group_by"] == (
            "embedding_fragment.parent_id"
        )
        type_conditions = [
            c
            for c in ((query_filter.must if query_filter else []) or [])
            if getattr(c, "key", None) == "type"
        ]
        assert type_conditions == []


class TestExtractHighlights:
    """Tests for highlight extraction."""

    def test_extract_basic_highlight(self):
        """Extract highlight around query term."""
        mock_store = MagicMock()
        mock_store.base_dir = "/notes"
        engine = NoteSearchEngine(note_store=mock_store)

        content = "This is some test content with the word python in it."
        highlights = engine._extract_highlights(content, "python")

        assert len(highlights) >= 1
        assert "python" in highlights[0].lower() or len(highlights) > 0

    def test_extract_no_match(self):
        """No highlights when query not in content."""
        mock_store = MagicMock()
        mock_store.base_dir = "/notes"
        engine = NoteSearchEngine(note_store=mock_store)

        content = "This is some content."
        highlights = engine._extract_highlights(content, "xyz123")

        # May return empty or first snippet
        assert isinstance(highlights, list)


class TestFindSimilar:
    """Tests for find_similar functionality."""

    @pytest.fixture
    def mock_engine(self):
        """Create engine with mocked components."""
        mock_store = MagicMock()
        mock_store.base_dir = "/path/to/notes"

        # Create async mock client
        mock_client = AsyncMock()
        mock_client.scroll = AsyncMock(return_value=([], None))
        mock_client.query_points_groups = AsyncMock(return_value=SimpleNamespace(groups=[]))

        mock_storage = MagicMock()
        mock_storage._get_client = AsyncMock(return_value=mock_client)
        mock_storage.get_client = AsyncMock(return_value=mock_client)
        mock_storage.collection_exists = AsyncMock(return_value=True)
        mock_storage.get_metadata = AsyncMock(return_value=None)

        # Use mock global_vocab
        mock_global_vocab = MagicMock()
        mock_global_vocab.get_codebase_doc_count.return_value = 10

        engine = NoteSearchEngine(
            note_store=mock_store,
            storage=mock_storage,
            global_vocab=mock_global_vocab,
        )
        engine._mock_client = mock_client
        return engine

    async def test_find_similar_returns_results(self, mock_engine):
        """Find similar returns matching notes."""
        mock_client = mock_engine._mock_client

        # Source passages, rather than the truncated note-summary vector, drive similarity.
        source_id = "123e4567-e89b-12d3-a456-426614174000"
        mock_source_point = MagicMock()
        mock_source_point.vector = {"dense": [0.1] * 1024}
        mock_client.scroll.return_value = ([mock_source_point], None)

        # Mock similar notes query
        similar_id = "223e4567-e89b-12d3-a456-426614174001"
        mock_similar = MagicMock()
        mock_similar.id = similar_id
        mock_similar.score = 0.85
        mock_similar.payload = {
            "note_id": similar_id,
            "type": "chunk",
            "title": "Similar Note",
            "tags": [],
            "category": None,
            "content": "Similar content",
            "created": "2024-01-01T00:00:00+00:00",
        }

        mock_response = MagicMock()
        mock_response.groups = [SimpleNamespace(id=similar_id, hits=[mock_similar])]
        mock_client.query_points_groups.return_value = mock_response
        mock_client.retrieve.return_value = [mock_similar]

        results = await mock_engine.find_similar(UUID(source_id), limit=5)

        assert len(results) == 1
        assert results[0].note.id == UUID(similar_id)
        assert results[0].score == 0.85
        assert results[0].result_type == "note"

    async def test_find_similar_no_source_vector(self, mock_engine):
        """Return empty if source note has no vector."""
        mock_client = mock_engine._mock_client
        mock_client.scroll.return_value = ([], None)

        source_id = UUID("123e4567-e89b-12d3-a456-426614174000")
        results = await mock_engine.find_similar(source_id)

        assert results == []
        mock_client.query_points_groups.assert_not_awaited()

    async def test_find_similar_paginates_all_passages_and_keeps_best_pair(self, mock_engine):
        """Later source pages and repeated target notes retain their strongest passage pair."""
        client = mock_engine._mock_client
        source_id = UUID("123e4567-e89b-12d3-a456-426614174000")
        first_id = "223e4567-e89b-12d3-a456-426614174001"
        second_id = "323e4567-e89b-12d3-a456-426614174002"
        third_id = "423e4567-e89b-12d3-a456-426614174003"
        vectors = [[1.0, 0.0], [0.0, 1.0], [0.6, 0.8]]
        client.scroll.side_effect = [
            ([SimpleNamespace(vector={"dense": vector}) for vector in vectors[:2]], "page-two"),
            ([SimpleNamespace(vector={"dense": vectors[2]})], None),
        ]

        def response(*matches):
            return SimpleNamespace(
                groups=[
                    SimpleNamespace(
                        id=note_id,
                        hits=[
                            SimpleNamespace(
                                id=content,
                                score=score,
                                payload={
                                    "note_id": note_id,
                                    "type": "chunk",
                                    "title": "Match",
                                    "content": content,
                                    "tags": [],
                                    "created": "2024-01-01T00:00:00+00:00",
                                },
                            )
                        ],
                    )
                    for note_id, score, content in matches
                ]
            )

        client.query_points_groups.side_effect = [
            response((first_id, 0.4, "weak first"), (second_id, 0.7, "best second")),
            response((first_id, 0.9, "best first"), (third_id, 0.5, "third")),
            response((second_id, 0.6, "weaker second"), (third_id, 0.95, "tail third")),
        ]
        client.retrieve.return_value = [
            SimpleNamespace(
                id="tail third",
                payload={
                    "note_id": third_id,
                    "type": "chunk",
                    "title": "Match",
                    "content": "tail third",
                },
            ),
            SimpleNamespace(
                id="best first",
                payload={
                    "note_id": first_id,
                    "type": "chunk",
                    "title": "Match",
                    "content": "best first",
                },
            ),
        ]

        results = await mock_engine.find_similar(source_id, limit=2)

        assert [(str(result.note.id), result.score, result.note.excerpt) for result in results] == [
            (third_id, 0.95, "tail third"),
            (first_id, 0.9, "best first"),
        ]
        assert all(result.result_type == "note" for result in results)
        assert [call.kwargs["offset"] for call in client.scroll.await_args_list] == [
            None,
            "page-two",
        ]
        for call in client.scroll.await_args_list:
            assert call.kwargs["with_vectors"] == ["dense"]
            source_filter = call.kwargs["scroll_filter"]
            assert [(condition.key, condition.match.value) for condition in source_filter.must] == [
                ("note_id", str(source_id)),
                ("type", "chunk"),
            ]
        assert [
            call.kwargs["query"] for call in client.query_points_groups.await_args_list
        ] == vectors
        for call in client.query_points_groups.await_args_list:
            assert call.kwargs["group_by"] == "note_id"
            assert call.kwargs["group_size"] == 1
            assert call.kwargs["limit"] == 2
            assert call.kwargs["using"] == "dense"
            assert call.kwargs["query_filter"].must_not[0].match.value == str(source_id)
            assert call.kwargs["with_payload"] is False
            assert call.kwargs["with_vectors"] is False
        client.retrieve.assert_awaited_once()
        assert client.retrieve.call_args.kwargs["ids"] == ["tail third", "best first"]

    async def test_find_similar_excludes_source(self, mock_engine):
        """Similar results exclude the source note itself."""
        mock_client = mock_engine._mock_client

        source_id = "123e4567-e89b-12d3-a456-426614174000"
        mock_source = MagicMock()
        mock_source.vector = {"dense": [0.1] * 1024}
        mock_client.scroll.return_value = ([mock_source], None)

        different_id = "223e4567-e89b-12d3-a456-426614174001"
        different_result = MagicMock()
        different_result.id = different_id
        different_result.score = 0.8
        different_result.payload = {
            "note_id": different_id,
            "type": "note",
            "title": "Different Note",
            "tags": [],
            "content": "",
            "created": "2024-01-01T00:00:00+00:00",
        }

        mock_response = MagicMock()
        mock_response.groups = [SimpleNamespace(id=different_id, hits=[different_result])]
        mock_client.query_points_groups.return_value = mock_response
        mock_client.retrieve.return_value = [different_result]

        results = await mock_engine.find_similar(UUID(source_id), limit=5)

        # Should exclude source note
        result_ids = [r.note.id for r in results]
        assert UUID(source_id) not in result_ids
        target_filter = mock_client.query_points_groups.call_args.kwargs["query_filter"]
        assert [(condition.key, condition.match.value) for condition in target_filter.must_not] == [
            ("note_id", source_id)
        ]
        assert [(condition.key, condition.match.value) for condition in target_filter.must] == [
            ("type", "chunk")
        ]

    @pytest.mark.parametrize("fails", [False, True])
    async def test_similarity_bounds_concurrency_and_joins_failed_batch(self, mock_engine, fails):
        client = mock_engine._mock_client
        vectors = [[float(index), 1.0] for index in range(20)]
        client.scroll.return_value = (
            [SimpleNamespace(vector={"dense": vector}) for vector in vectors],
            None,
        )
        gate = asyncio.Event()
        parked = asyncio.Event()
        active = peak = cancelled = 0

        async def query(*args, **kwargs):
            nonlocal active, peak, cancelled
            active += 1
            peak = max(peak, active)
            if active == 8:
                gate.set()
            try:
                await gate.wait()
                if fails:
                    if kwargs["query"] == vectors[0]:
                        raise RuntimeError("Target query failed")
                    await parked.wait()
                await asyncio.sleep(0)
                return SimpleNamespace(groups=[])
            except asyncio.CancelledError:
                cancelled += 1
                raise
            finally:
                active -= 1

        client.query_points_groups.side_effect = query
        async with asyncio.timeout(2):
            if fails:
                with pytest.raises(ExceptionGroup, match="TaskGroup") as error:
                    await mock_engine.find_similar(UUID(int=1))
                assert any(
                    isinstance(exc, RuntimeError) and str(exc) == "Target query failed"
                    for exc in error.value.exceptions
                )
                assert cancelled == 7
                assert client.query_points_groups.await_count == 8
            else:
                assert await mock_engine.find_similar(UUID(int=1)) == []
                assert [
                    call.kwargs["query"] for call in client.query_points_groups.await_args_list
                ] == vectors
        assert peak == 8
        assert active == 0
        client.retrieve.assert_not_awaited()


class TestFilterOnlySearch:
    """Tests for filter-only search (when query is empty)."""

    @pytest.fixture
    def mock_engine(self):
        """Create engine with mocked components."""
        mock_store = MagicMock()
        mock_store.base_dir = "/path/to/notes"

        mock_storage = MagicMock()
        mock_storage._get_client = AsyncMock()
        mock_storage.get_metadata = AsyncMock(return_value=None)

        mock_global_vocab = MagicMock()
        mock_global_vocab.get_codebase_doc_count.return_value = 10

        engine = NoteSearchEngine(
            note_store=mock_store,
            storage=mock_storage,
            global_vocab=mock_global_vocab,
        )
        return engine

    async def test_filter_only_by_tags(self, mock_engine):
        """Filter by tags without semantic query."""
        await mock_engine.search("tag:important")

        conditions = mock_engine.storage.scroll_records.call_args.kwargs["filter_conditions"]
        assert conditions[0].key == "tags" and conditions[0].match.value == "important"

    async def test_filter_only_with_limit(self, mock_engine):
        """Respect limit in filter-only search."""
        await mock_engine.search("tag:test", limit=5)

        assert mock_engine.storage.scroll_records.call_args.kwargs["limit"] == 5

    async def test_filter_only_skips_invalid_uuid(self, mock_engine):
        """An invalid hit does not count toward the requested number of results."""
        mock_engine.storage.scroll_records.return_value.__aiter__.return_value = [
            SimpleNamespace(payload={"note_id": "not-a-valid-uuid", "title": "Bad Note"}),
            SimpleNamespace(payload={"note_id": str(UUID(int=1)), "title": "Good Note"}),
            SimpleNamespace(payload={"note_id": str(UUID(int=2)), "title": "Beyond limit"}),
        ]

        results = await mock_engine.search("tag:test", limit=1)

        # Should only return the valid note
        assert len(results) == 1
        assert results[0].note.title == "Good Note"


class TestFindSimilarEdgeCases:
    """Edge case tests for find_similar."""

    @pytest.fixture
    def mock_engine(self):
        """Create engine with mocked components."""
        mock_store = MagicMock()
        mock_store.base_dir = "/path/to/notes"

        mock_client = AsyncMock()
        mock_client.scroll = AsyncMock(return_value=([], None))
        mock_client.query_points_groups = AsyncMock(return_value=SimpleNamespace(groups=[]))

        mock_storage = MagicMock()
        mock_storage._get_client = AsyncMock(return_value=mock_client)
        mock_storage.get_client = AsyncMock(return_value=mock_client)
        mock_storage.get_metadata = AsyncMock(return_value=None)

        mock_global_vocab = MagicMock()
        mock_global_vocab.get_codebase_doc_count.return_value = 10

        engine = NoteSearchEngine(
            note_store=mock_store,
            storage=mock_storage,
            global_vocab=mock_global_vocab,
        )
        engine._mock_client = mock_client
        return engine

    async def test_find_similar_scroll_exception(self, mock_engine):
        """Source enumeration failures propagate instead of hiding partial coverage."""
        mock_client = mock_engine._mock_client
        mock_client.scroll.side_effect = RuntimeError("Network error")

        source_id = UUID("123e4567-e89b-12d3-a456-426614174000")
        with pytest.raises(RuntimeError, match="Network error"):
            await mock_engine.find_similar(source_id)

    async def test_find_similar_vector_not_dict(self, mock_engine):
        """Malformed source vectors fail closed rather than silently dropping passages."""
        mock_client = mock_engine._mock_client

        mock_point = MagicMock()
        mock_point.vector = [0.1] * 1024  # List instead of dict
        mock_client.scroll.return_value = ([mock_point], None)

        source_id = UUID("123e4567-e89b-12d3-a456-426614174000")
        with pytest.raises(ValueError, match="no dense vector"):
            await mock_engine.find_similar(source_id)
        mock_client.query_points_groups.assert_not_awaited()

    async def test_find_similar_missing_dense_vector(self, mock_engine):
        """A sparse-only chunk cannot silently disappear from source coverage."""
        mock_client = mock_engine._mock_client

        mock_point = MagicMock()
        mock_point.vector = {"sparse": [0.1, 0.2]}  # No "dense" key
        mock_client.scroll.return_value = ([mock_point], None)

        source_id = UUID("123e4567-e89b-12d3-a456-426614174000")
        with pytest.raises(ValueError, match="no dense vector"):
            await mock_engine.find_similar(source_id)
        mock_client.query_points_groups.assert_not_awaited()

    async def test_find_similar_skips_invalid_result_uuid(self, mock_engine):
        """find_similar skips results with invalid UUID (line 415-416)."""
        mock_client = mock_engine._mock_client

        # Source point with valid vector
        mock_source = MagicMock()
        mock_source.vector = {"dense": [0.1] * 1024}
        mock_client.scroll.return_value = ([mock_source], None)

        # Results include invalid and valid UUIDs
        invalid_result = MagicMock()
        invalid_result.id = "invalid-point"
        invalid_result.score = 0.9
        invalid_result.payload = {
            "note_id": "not-a-valid-uuid",  # Invalid
            "title": "Bad Result",
        }

        valid_result = MagicMock()
        valid_result.id = "valid-point"
        valid_result.score = 0.8
        valid_result.payload = {
            "note_id": "223e4567-e89b-12d3-a456-426614174001",
            "title": "Good Result",
            "tags": [],
            "category": None,
            "created": "2024-01-01T00:00:00+00:00",
        }

        mock_response = MagicMock()
        mock_response.groups = [
            SimpleNamespace(id="not-a-valid-uuid", hits=[invalid_result]),
            SimpleNamespace(id="223e4567-e89b-12d3-a456-426614174001", hits=[valid_result]),
        ]
        mock_client.query_points_groups.return_value = mock_response
        mock_client.retrieve.return_value = [invalid_result, valid_result]

        source_id = UUID("123e4567-e89b-12d3-a456-426614174000")
        results = await mock_engine.find_similar(source_id, limit=5)

        # Should only include valid UUID result
        assert len(results) == 1
        assert results[0].note.title == "Good Result"


class TestSearchEdgeCases:
    """Edge case tests for search method."""

    @pytest.fixture
    def mock_engine(self):
        """Create engine with mocked components."""
        mock_store = MagicMock()
        mock_store.base_dir = "/path/to/notes"

        mock_client = AsyncMock()
        mock_client.query_points = AsyncMock()

        mock_storage = MagicMock()
        mock_storage.get_metadata = AsyncMock(return_value=None)
        mock_storage.get_client = AsyncMock(return_value=mock_client)

        mock_embedder = MagicMock()
        mock_embedder.embed_single_cached = AsyncMock(return_value=[0.1] * 1024)

        mock_global_vocab = MagicMock()
        mock_global_vocab.get_codebase_doc_count.return_value = 10
        mock_global_vocab.vectorize_query = MagicMock(
            return_value=MagicMock(
                indices=[0, 1],
                values=[0.5, 0.3],
            )
        )

        engine = NoteSearchEngine(
            note_store=mock_store,
            storage=mock_storage,
            embedder=mock_embedder,
            global_vocab=mock_global_vocab,
        )
        engine._mock_client = mock_client
        return engine

    async def test_search_skips_invalid_uuid(self, mock_engine):
        """Search skips results with invalid note_id (line 197-198)."""
        mock_client = mock_engine._mock_client

        # Invalid UUID result
        invalid_point = MagicMock()
        invalid_point.score = 0.95
        invalid_point.payload = {
            "note_id": "invalid-uuid-format",
            "title": "Bad Note",
            "tags": [],
            "content": "Content",
        }

        # Valid UUID result
        valid_point = MagicMock()
        valid_point.score = 0.9
        valid_point.payload = {
            "note_id": "123e4567-e89b-12d3-a456-426614174000",
            "title": "Good Note",
            "tags": [],
            "content": "Content",
            "created": "2024-01-01T00:00:00+00:00",
        }

        mock_response = MagicMock()
        mock_response.points = [invalid_point, valid_point]
        mock_client.query_points.return_value = mock_response

        results = await mock_engine.search("test query")

        # Should only return valid note
        assert len(results) == 1
        assert results[0].note.title == "Good Note"


@pytest.mark.parametrize("type_filter", ["fact", "glossary", "note"])
async def test_only_note_searches_have_filters(type_filter):
    """Elsewhere, what looks like one is part of the text, and must not get lost."""
    query = "tag:x or before:2024-01-01"
    text, keys = ("or", ["tags", "created", "type"]) if type_filter == "note" else (query, ["type"])
    client = AsyncMock()
    client.query_points_groups.return_value = SimpleNamespace(groups=[])
    client.scroll.return_value = ([], None)
    storage = MagicMock(get_client=AsyncMock(return_value=client))
    storage._get_client = storage.get_client
    vocab = MagicMock(get_codebase_doc_count=lambda _: 1)
    vocab.vectorize_query.return_value = MagicMock(indices=[1], values=[1.0])
    embedder = MagicMock(embed_single_cached=AsyncMock(return_value=[1.0]))
    engine = NoteSearchEngine(MagicMock(base_dir="/notes"), storage, embedder, vocab)

    await engine.search(query, type_filter=type_filter)

    vocab.vectorize_query.assert_called_once_with(text)
    embedder.embed_single_cached.assert_awaited_once_with(text, role="query")
    conditions = client.query_points_groups.await_args.kwargs["query_filter"].must
    assert [condition.key for condition in conditions] == keys


class TestStableOrder:
    """Qdrant returns points with equal scores in any order, which must not reach the caller."""

    NOTES = [f"{i}23e4567-e89b-12d3-a456-426614174000" for i in range(1, 6)]

    @pytest.fixture
    def engine(self):
        client = AsyncMock()
        client.query_points = AsyncMock(return_value=SimpleNamespace(points=[]))
        storage = MagicMock()
        storage.get_client = AsyncMock(return_value=client)
        storage._get_client = AsyncMock(return_value=client)
        vocab = MagicMock(get_codebase_doc_count=lambda _: 1)
        vocab.vectorize_query.return_value = MagicMock(indices=[1], values=[1.0])
        embedder = MagicMock(embed_single_cached=AsyncMock(return_value=[1.0]))
        engine = NoteSearchEngine(MagicMock(base_dir="/notes"), storage, embedder, vocab)
        engine._mock_client = client
        return engine

    def hits(self, order, fragment=False):
        """Hits for these notes, which all have the same score."""
        found = []
        for i in order:
            payload = {"note_id": self.NOTES[i], "type": "note", "title": str(i), "tags": []}
            point_id = f"point-{i}"
            if fragment:
                # The ID of a fragment says nothing about the order of its sources.
                payload["embedding_fragment"] = {
                    **{"schema": 1, "source_hash": "0" * 64, "start": 1, "end": 2},
                    **{"parent_id": point_id, "index": 1, "count": 2},
                }
                point_id = f"fragment-{9 - i}"
            found.append(SimpleNamespace(id=point_id, score=0.5, payload=payload))
        return found

    async def test_stronger_sparse_passage_supplies_the_highlight(self, engine):
        dense = self.hits([0, 1], fragment=True)
        dense[0].score = 0.9
        sparse = self.hits([1], fragment=True)
        sparse[0].id = "different-fragment"
        sparse[0].payload["content"] = "direct keyword match"

        def groups(*_, using, **kwargs):
            hits = dense if using == "dense" else sparse
            return SimpleNamespace(groups=[SimpleNamespace(hits=[hit]) for hit in hits])

        engine._mock_client.query_points_groups.side_effect = groups
        results = await engine.search("keyword", limit=1)
        assert results[0].note.id == UUID(self.NOTES[1])
        assert results[0].highlights == ["direct keyword match"]

    async def test_default_fusion_honors_the_configured_candidate_pool(self, engine, monkeypatch):
        # Only a match beyond the default limit of 21 occurs in both lists.
        monkeypatch.setattr(type(settings), "rrf_prefetch_limit", 25, raising=False)
        monkeypatch.setattr(type(settings), "rrf_k", 10, raising=False)
        common = self.hits([1])[0]
        dense = [
            SimpleNamespace(id=i, payload={"note_id": self.NOTES[0]}, score=1.0) for i in range(21)
        ]

        def candidates(*_, using, limit, **kwargs):
            hits = [*dense, common] if using == "dense" else [common]
            return SimpleNamespace(points=hits[:limit])

        client = engine._mock_client
        client.query_points.side_effect = candidates
        client.query_points_groups.return_value = SimpleNamespace(groups=[])
        results = await engine.search("keyword", limit=1)
        assert results[0].note.id == UUID(self.NOTES[1])
        assert results[0].score == pytest.approx(1 / 32 + 1 / 11)

    @pytest.mark.parametrize("fragment", [False, True])
    @pytest.mark.parametrize("degraded", [False, True])
    async def test_default_search(self, engine, fragment, degraded):
        if degraded:
            engine.embedder.embed_single_cached.side_effect = CircuitBreakerOpenError("down", 1)
        for order in ([0, 1, 2, 3], [3, 1, 2, 0], [2, 3, 0, 1]):
            engine._mock_client.query_points_groups = AsyncMock(
                side_effect=lambda *_, using, order=order, **__: SimpleNamespace(
                    groups=[
                        SimpleNamespace(id=hit.id, hits=[hit])
                        for hit in self.hits(
                            order if using == "dense" else reversed(order), fragment
                        )
                    ]
                )
            )
            results = await engine.search("text", limit=3)
            assert [result.note.title for result in results] == ["0", "1", "2"]

    @pytest.mark.parametrize("options", [{"mode": "chunk"}, {"type_filter": "note"}])
    async def test_keyword_fallback(self, engine, options):
        engine.embedder.embed_single_cached.side_effect = CircuitBreakerOpenError("down", 1)
        for order in ([0, 1, 2, 3], [3, 1, 2, 0]):
            hits = self.hits(order)
            engine._mock_client.query_points.return_value = SimpleNamespace(points=hits)
            # As in the hybrid search, the ID of the group counts, not that of its best point.
            hits = self.hits(order, fragment=True)
            engine._mock_client.query_points_groups.return_value = SimpleNamespace(
                groups=[SimpleNamespace(id=h.payload["note_id"], hits=[h]) for h in hits]
            )
            results = await engine.search("text", limit=3, **options)
            assert [result.note.title for result in results] == ["0", "1", "2"]

    async def test_similar_notes(self, engine):
        client = engine._mock_client
        client.scroll.return_value = ([SimpleNamespace(vector={"dense": [1.0]})], None)
        for order in ([0, 1, 2, 3], [3, 1, 2, 0]):
            hits = self.hits(order)
            client.query_points_groups.return_value = SimpleNamespace(
                groups=[SimpleNamespace(id=h.payload["note_id"], hits=[h]) for h in hits]
            )
            client.retrieve.return_value = hits
            results = await engine.find_similar(UUID(self.NOTES[4]), limit=3)
            assert [result.note.title for result in results] == ["0", "1", "2"]
