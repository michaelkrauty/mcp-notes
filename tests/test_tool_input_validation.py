"""Tests for tool input validation hardening:

- revalidate_fact_sources refuses a no-argument global reset
- add_fact / update_fact / add_facts_batch reject out-of-range confidence
- add_fact / add_facts_batch reject blank subject_type / object_type
- conflicting, missing or invalid arguments are rejected
- rename_tag / merge_tags normalize a spaced source tag to the stored form
"""

import sys
from unittest.mock import AsyncMock, MagicMock, patch
from uuid import UUID

import pytest
from vector_core.errors import ErrorCode, is_error_response

import mcp_notes.singletons as singletons_module
import mcp_notes.tools.facts as facts_mod
from mcp_notes.facts import FactStore, SourceIntegrityManager
from mcp_notes.tools import glossary, notes, organize, search
from tests.tool_calls import (
    add_fact,
    add_facts_batch,
    merge_tags,
    query_facts,
    rename_tag,
    revalidate_fact_sources,
    update_fact,
)


@pytest.fixture
def temp_fact_store(tmp_path, monkeypatch, mock_collection_mutation):
    """Inject a temporary SQLite-backed FactStore (no Qdrant/embeddings needed)."""
    original = singletons_module._fact_store.get_if_initialized()
    store = FactStore(db_path=tmp_path / "test_facts.db")
    singletons_module._fact_store.set_instance(store)
    monkeypatch.setattr(facts_mod, "get_fact_indexer", AsyncMock(return_value=AsyncMock()))
    yield store
    store.close()
    singletons_module._fact_store.set_instance(original)


class TestRevalidateGuard:
    """revalidate_fact_sources must not reset every source on an empty call."""

    async def test_no_args_refuses_global_reset(self):
        # Guard returns before the integrity manager is touched, so no fixture
        # is needed: an accidental empty call must fail fast.
        result = await revalidate_fact_sources()
        assert is_error_response(result)
        assert result["error_code"] == ErrorCode.INVALID_INPUT.value

    async def test_blank_strings_refuse_global_reset(self):
        result = await revalidate_fact_sources(source_id="", source_type="")
        assert is_error_response(result)
        assert result["error_code"] == ErrorCode.INVALID_INPUT.value

    async def test_guard_returns_before_touching_integrity_manager(self):
        # Fail-fast: the no-arg guard must short-circuit before any service access.
        with patch("mcp_notes.tools.facts.get_integrity_manager") as get_mgr:
            result = await revalidate_fact_sources()
        assert is_error_response(result)
        get_mgr.assert_not_called()


class TestConfidenceBounds:
    """confidence is documented as 0.0-1.0; out-of-range values are rejected."""

    async def test_add_fact_rejects_out_of_range(self, temp_fact_store, mock_collection_mutation):
        result = await add_fact(subject="A", predicate="rel", object="B", confidence=1.5)
        assert is_error_response(result)
        assert result["error_code"] == ErrorCode.INVALID_INPUT.value
        mock_collection_mutation.assert_not_awaited()

    async def test_add_fact_rejects_negative(self, temp_fact_store, mock_collection_mutation):
        result = await add_fact(subject="A", predicate="rel", object="B", confidence=-0.1)
        assert is_error_response(result)
        assert result["error_code"] == ErrorCode.INVALID_INPUT.value
        mock_collection_mutation.assert_not_awaited()

    async def test_add_fact_accepts_in_range(self, temp_fact_store):
        result = await add_fact(subject="A", predicate="rel", object="B", confidence=0.5)
        assert "id" in result
        assert result["confidence"] == 0.5

    async def test_add_fact_accepts_boundaries(self, temp_fact_store):
        # 0.0 and 1.0 are valid (inclusive bounds).
        for i, c in enumerate((0.0, 1.0)):
            result = await add_fact(subject=f"S{i}", predicate="rel", object="O", confidence=c)
            assert result.get("confidence") == c

    async def test_add_fact_defaults_to_full_confidence(self, temp_fact_store):
        result = await add_fact(subject="A", predicate="rel", object="B")
        assert result["confidence"] == 1.0

    async def test_update_fact_rejects_out_of_range(
        self, temp_fact_store, mock_collection_mutation
    ):
        created = await add_fact(subject="A", predicate="rel", object="B")
        mock_collection_mutation.reset_mock()
        result = await update_fact(fact_id=created["id"], confidence=2.0)
        assert is_error_response(result)
        assert result["error_code"] == ErrorCode.INVALID_INPUT.value
        mock_collection_mutation.assert_not_awaited()

    async def test_update_fact_none_confidence_is_allowed(self, temp_fact_store):
        created = await add_fact(subject="A", predicate="rel", object="B")
        # confidence omitted (None) must not trip the bounds check.
        result = await update_fact(fact_id=created["id"], context="updated")
        assert "id" in result

    async def test_batch_rejects_only_the_bad_item(self, temp_fact_store):
        result = await add_facts_batch(
            [
                {"subject": "A", "predicate": "rel", "object": "B", "confidence": 0.9},
                {"subject": "C", "predicate": "rel", "object": "D", "confidence": 5.0},
            ]
        )
        assert result["added"] == 1
        assert len(result["errors"]) == 1
        assert result["errors"][0]["index"] == 1
        assert "confidence" in result["errors"][0]["error"]

    async def test_batch_rejects_none_and_nonnumeric(self, temp_fact_store):
        # Raw dict input: null and non-numeric confidence are rejected per-item,
        # not passed through to the NOT NULL column.
        result = await add_facts_batch(
            [
                {"subject": "A", "predicate": "rel", "object": "B"},  # defaults to 1.0
                {"subject": "C", "predicate": "rel", "object": "D", "confidence": None},
                {"subject": "E", "predicate": "rel", "object": "F", "confidence": "high"},
            ]
        )
        assert result["added"] == 1
        assert {e["index"] for e in result["errors"]} == {1, 2}


class TestTypeValidation:
    """subject_type / object_type must be non-blank; the tool layer returns a
    structured error dict instead of letting the store raise ValueError."""

    async def test_add_fact_rejects_blank_subject_type(
        self, temp_fact_store, mock_collection_mutation
    ):
        result = await add_fact(subject="A", predicate="rel", object="B", subject_type="   ")
        assert is_error_response(result)
        assert result["error_code"] == ErrorCode.INVALID_INPUT.value
        assert "subject_type" in result["message"]
        mock_collection_mutation.assert_not_awaited()

    async def test_add_fact_rejects_empty_object_type(
        self, temp_fact_store, mock_collection_mutation
    ):
        result = await add_fact(subject="A", predicate="rel", object="B", object_type="")
        assert is_error_response(result)
        assert result["error_code"] == ErrorCode.INVALID_INPUT.value
        assert "object_type" in result["message"]
        mock_collection_mutation.assert_not_awaited()

    async def test_add_fact_accepts_explicit_types(self, temp_fact_store):
        result = await add_fact(
            subject="A",
            predicate="works_at",
            object="B",
            subject_type="person",
            object_type="organization",
        )
        assert result["subject_type"] == "person"
        assert result["object_type"] == "organization"

    async def test_batch_blank_type_rejects_only_the_bad_item(self, temp_fact_store):
        # The bad item lands in errors; items after it must still be processed
        # (a store-level ValueError would abort the rest of the batch).
        result = await add_facts_batch(
            [
                {"subject": "A", "predicate": "rel", "object": "B"},
                {"subject": "C", "predicate": "rel", "object": "D", "object_type": "  "},
                {"subject": "E", "predicate": "rel", "object": "F", "subject_type": "person"},
            ]
        )
        assert result["added"] == 2
        assert len(result["errors"]) == 1
        assert result["errors"][0]["index"] == 1
        assert "object_type" in result["errors"][0]["error"]


class TestTagNormalization:
    """rename_tag / merge_tags must normalize a spaced source tag to the
    stored hyphenated form so it actually matches."""

    @pytest.fixture(autouse=True)
    def mutation_boundary(self, mock_collection_mutation):
        """Tag tests stub migration alongside their store and indexer mocks."""

    @staticmethod
    def _mocks_with_tag(stored_tag: str):
        summary = MagicMock()
        summary.id = "note-1"
        summary.title = "Title"
        summary.tags = [stored_tag, "keep"]
        store = MagicMock()
        store.list_all.return_value = [summary]
        store.get_note_path.return_value = "/notes/note-1.md"
        indexer = MagicMock()
        indexer.index_all = AsyncMock()
        return store, indexer

    async def test_rename_tag_matches_spaced_source(self):
        store, indexer = self._mocks_with_tag("my-tag")
        with (
            patch("mcp_notes.tools.organize.get_store", return_value=store),
            patch("mcp_notes.tools.organize.get_git", return_value=MagicMock()),
            patch("mcp_notes.tools.organize.get_indexer", new=AsyncMock(return_value=indexer)),
        ):
            result = await rename_tag(old_tag="my tag", new_tag="renamed")

        assert result["updated_count"] == 1
        new_tags = store.update.call_args.kwargs["tags"]
        assert "renamed" in new_tags
        assert "my-tag" not in new_tags

    async def test_merge_tags_matches_spaced_source(self):
        store, indexer = self._mocks_with_tag("my-tag")
        with (
            patch("mcp_notes.tools.organize.get_store", return_value=store),
            patch("mcp_notes.tools.organize.get_git", return_value=MagicMock()),
            patch("mcp_notes.tools.organize.get_indexer", new=AsyncMock(return_value=indexer)),
        ):
            result = await merge_tags(source_tags=["my tag"], target_tag="merged")

        assert result["updated_count"] == 1
        new_tags = store.update.call_args.kwargs["tags"]
        assert "merged" in new_tags
        assert "my-tag" not in new_tags


NOTE_ID = "00000000-0000-0000-0000-000000000001"


@pytest.mark.parametrize(
    ("tool", "kwargs", "message"),
    [
        (search.search_notes, {"similar_to": NOTE_ID, "query": "text"}, "similar_to"),
        (search.search_notes, {"similar_to": NOTE_ID, "tags": ["work"]}, "similar_to"),
        (search.search_notes, {}, "Provide a query"),
        (search.search_notes, {"query": "a", "after": "yesterday"}, "Invalid after date"),
        (search.search_notes, {"query": "a", "before": "2024-02-30"}, "Invalid before date"),
        (search.search_notes, {"query": "a", "after": ""}, "Invalid after date"),
        (search.search_notes, {"query": "a after:2024-02-30"}, "after:2024-02-30"),
        (search.search_notes, {"query": "a after:soon"}, "after:soon"),
        (search.search_notes, {"query": "a after:2024-01-01junk"}, "after:2024-01-01junk"),
        (search.search_notes, {"query": "a after:2024-01-01 after:junk"}, "after:junk"),
        (
            search.search_notes,
            {"query": "a before:2024-01-01", "after": "2024-01-02"},
            "after (2024-01-02) must be earlier than before (2024-01-01)",
        ),
        (notes.create_note, {"title": " ", "content": "a"}, "title cannot be empty"),
        (notes.update_note, {"note_id": NOTE_ID}, "at least one of title"),
        (notes.update_note, {"note_id": NOTE_ID, "title": ""}, "title cannot be empty"),
        (notes.update_note, {"note_id": NOTE_ID, "restore_version": "a", "tags": []}, "field"),
        (organize.organize_notes, {"kind": "tag", "sources": [], "target": "a"}, "empty"),
        (organize.organize_notes, {"kind": "tag", "sources": ["a", " "], "target": "b"}, "empty"),
        (organize.organize_notes, {"kind": "tag", "sources": ["a"], "target": "-"}, "target tag"),
        (
            organize.organize_notes,
            {"kind": "category", "sources": ["a", "b"], "target": "c"},
            "exactly one category",
        ),
        (organize.organize_notes, {"kind": "category", "sources": [], "target": "c"}, "exactly"),
        (organize.organize_notes, {"kind": "category", "sources": [""], "target": "c"}, "empty"),
        (glossary.query_glossary, {"query": "a", "term": "b"}, "term"),
        (glossary.query_glossary, {"domain": "a", "term": "b"}, "term"),
        (glossary.query_glossary, {"query": " "}, "query"),
        (glossary.manage_glossary, {"action": "add", "term": "a"}, "requires expansion, defin"),
        (
            glossary.manage_glossary,
            {"action": "add", "term_or_id": "a", "term": "a", "expansion": "b", "definition": "c"},
            "add does not accept term_or_id",
        ),
        (glossary.manage_glossary, {"action": "update", "term": "a"}, "requires term_or_id"),
        (glossary.manage_glossary, {"action": "update", "term_or_id": "a"}, "at least one field"),
        (glossary.manage_glossary, {"action": "delete"}, "requires term_or_id"),
        (
            glossary.manage_glossary,
            {"action": "delete", "term_or_id": "a", "definition": "b", "aliases": []},
            "delete does not accept definition, aliases",
        ),
        (facts_mod.query_facts, {"query": "a", "entity": "b"}, "query and entity"),
        (facts_mod.query_facts, {"neighbors_of": "a", "connect_from": "b"}, "neighbors_of and"),
        (facts_mod.query_facts, {"query": "a", "subject": "b"}, "subject"),
        (facts_mod.query_facts, {"query": ""}, "query"),
        (facts_mod.query_facts, {"entity": "a", "object_type": "b"}, "object_type"),
        (facts_mod.query_facts, {"connect_from": "a", "valid_at": "2026-01-01"}, "valid_at"),
        (facts_mod.query_facts, {"connect_to": "a"}, "requires connect_from"),
        (facts_mod.query_facts, {"entity": "a", "max_depth": 2}, "requires connect_from"),
        (facts_mod.query_facts, {"connect_from": "a", "max_depth": 11}, "between 1 and 10"),
        (facts_mod.query_facts, {"valid_at": "2024"}, "valid_at"),
        (facts_mod.query_facts, {"min_confidence": 2}, "min_confidence"),
        (facts_mod.edit_fact, {"fact_id": NOTE_ID}, "at least one of context"),
        (facts_mod.edit_fact, {"fact_id": NOTE_ID, "valid_to": "soon"}, "valid_to"),
        (facts_mod.verify_facts, {"status": "active"}, "status"),
        (facts_mod.verify_facts, {"fact_id": NOTE_ID, "status": "deleted"}, "fact_id cannot"),
        (facts_mod.verify_facts, {"fact_id": NOTE_ID, "limit": 5}, "fact_id cannot"),
        (facts_mod.revalidate_sources, {}, "source_id or source_type"),
        (
            facts_mod.revalidate_sources,
            {"fact_id": NOTE_ID, "source_id": NOTE_ID},
            "fact_id cannot be combined",
        ),
        (
            facts_mod.revalidate_sources,
            {"fact_id": NOTE_ID, "source_type": "note"},
            "fact_id cannot be combined",
        ),
        (facts_mod.revalidate_sources, {"source_type": "web"}, "Invalid source_type"),
    ],
)
async def test_tools_reject_bad_arguments(tool, kwargs, message, monkeypatch):
    def unexpected():
        raise AssertionError("arguments must be checked before anything changes")

    module = sys.modules[tool.__module__]
    # Reading a store is harmless, unlike opening the index or changing anything.
    for name in [name for name in vars(module) if name.startswith("get_") and name != "get_status"]:
        if name not in ("get_store", "get_fact_store"):
            monkeypatch.setattr(module, name, unexpected)
    result = await tool(**kwargs)
    assert result.is_error
    assert result.structured_content["error"]["code"] in ("invalid_input", "validation_failed")
    assert message in result.structured_content["error"]["message"]


@pytest.mark.parametrize(
    ("tool", "kwargs"),
    [
        (search.search_notes, {"similar_to": "x"}),
        (notes.read_note, {"note_id": "x"}),
        (notes.update_note, {"note_id": "x", "title": "a"}),
        (notes.delete_note, {"note_id": "x"}),
        (facts_mod.edit_fact, {"fact_id": "x", "context": "a"}),
        (facts_mod.delete_fact, {"fact_id": "x"}),
        (facts_mod.verify_facts, {"fact_id": "x"}),
        (facts_mod.revalidate_sources, {"fact_id": "x"}),
        (facts_mod.revalidate_sources, {"source_id": "x"}),
    ],
)
async def test_tools_reject_invalid_uuids(tool, kwargs):
    result = await tool(**kwargs)
    assert result.is_error
    assert result.structured_content == {
        "error": {"code": "invalid_uuid", "message": "Invalid UUID: x"}
    }


@pytest.mark.parametrize("kind", ["tag", "category"])
async def test_organize_previews_unless_told_to_write(monkeypatch, kind):
    store, _ = TestTagNormalization._mocks_with_tag("old")
    store.list_all.return_value[0].category = "old/child"
    monkeypatch.setattr(organize, "get_store", lambda: store)
    result = await organize.organize_notes(kind, ["old"], "new")
    assert result == {
        "dry_run": True,
        "affected_count": 1,
        "affected_notes": [{"id": "note-1", "title": "Title"}],
    }
    store.update.assert_not_called()


async def test_fact_modes(temp_fact_store):
    fact = await add_fact("A", "knows", "B")
    other = await add_fact("B", "knows", "C")
    assert [f["id"] for f in await query_facts()] == [other["id"], fact["id"]]
    assert [f["id"] for f in await query_facts(subject="a")] == [fact["id"]]
    assert [f["id"] for f in await query_facts(entity="B")] == [other["id"], fact["id"]]
    neighbors = await query_facts(neighbors_of="B")
    assert {(n["id"], n["entity"], n["direction"]) for n in neighbors} == {
        (fact["id"], "A", "incoming"),
        (other["id"], "C", "outgoing"),
    }
    paths = await query_facts(connect_from="A", connect_to="C")
    assert paths[0]["entities"] == ["A", "B", "C"]
    # Every mode has the same envelope and limit.
    for mode in ({}, {"predicate": "knows"}, {"entity": "B"}, {"neighbors_of": "B"}):
        result = await facts_mod.query_facts(**mode, limit=1)
        assert (len(result["results"]), result["truncated"]) == (1, True), mode
        result = await facts_mod.query_facts(**mode, limit=2)
        assert (len(result["results"]), result["truncated"]) == (2, False), mode
    result = await facts_mod.query_facts(connect_from="A", limit=1)
    assert (len(result["results"]), result["truncated"]) == (1, True)


async def test_sources_are_verified_and_revalidated(temp_fact_store, monkeypatch):
    note_id = str(singletons_module.get_store().create("Source", "A knows B").id)
    source = {"source_type": "note", "source_id": note_id}
    fact = await add_fact("A", "knows", "B", **source)
    other = await add_fact("B", "knows", "C", **source)
    manager = SourceIntegrityManager(fact_store=temp_fact_store)
    monkeypatch.setattr(facts_mod, "get_integrity_manager", lambda: manager)

    async def stale(**options):
        return {fact["id"] for fact in (await facts_mod.verify_facts(**options))["results"]}

    assert await stale() == set()
    manager.mark_note_modified(UUID(note_id))
    report = await facts_mod.verify_facts(limit=1)
    assert report["statistics"]["needs_attention"] == 2
    assert (len(report["results"]), report["truncated"]) == (1, True)
    assert await stale() == await stale(status="modified") == {fact["id"], other["id"]}
    assert await stale(status="deleted") == set()
    checked = await facts_mod.verify_facts(fact_id=fact["id"])
    assert (checked["id"], checked["modified_sources"]) == (fact["id"], 1)

    # Only the fact that was checked is current again, not every fact with this source.
    before = temp_fact_store.read(UUID(fact["id"])).modified
    assert await revalidate_fact_sources(fact_id=fact["id"]) == {"revalidated_count": 1}
    assert await stale() == {other["id"]}
    assert temp_fact_store.read(UUID(fact["id"])).modified > before
    assert await revalidate_fact_sources(source_id=note_id, source_type="note") == {
        "revalidated_count": 2
    }
    assert await stale() == set()


@pytest.mark.parametrize("tool", [facts_mod.verify_facts, facts_mod.revalidate_sources])
async def test_unknown_fact_is_not_reported_as_sound(temp_fact_store, tool):
    result = await tool(fact_id=NOTE_ID)
    assert result.structured_content["error"]["code"] == "fact_not_found"
