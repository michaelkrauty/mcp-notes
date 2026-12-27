"""The CLI and MCP adapters share operations, not transport dependencies."""

import inspect
import shutil
import sqlite3
import subprocess
import sys
from contextlib import asynccontextmanager
from datetime import UTC, date, datetime
from functools import partial
from pathlib import Path
from types import SimpleNamespace
from unittest.mock import AsyncMock, MagicMock, Mock
from uuid import UUID, uuid4

import pytest
from pydantic import ValidationError
from vector_core.errors import EmbeddingUnavailableError
from vector_core.facts import FactSource, FactStore, SourceIntegrityManager, SourceType
from vector_core.glossary import GlossaryStore
from vector_core.settings import clear_service_settings_cache
from vector_core.storage.qdrant import QdrantConnectionError

from mcp_notes.models import IndexStatus, NoteSummary, SearchResult, SearchResults
from mcp_notes.ops import (
    Deps,
    categories,
    facts,
    glossary,
    health,
    integrity,
    notes,
    search,
    tags,
    versioning,
)
from mcp_notes.ops.errors import error_code
from mcp_notes.settings import NotesSettings, settings
from mcp_notes.singletons import get_integrity_manager
from mcp_notes.storage.filesystem import NoteStore
from mcp_notes.tools import facts as fact_tools
from mcp_notes.tools import glossary as glossary_tools
from mcp_notes.tools import health as health_tools
from mcp_notes.tools import notes as note_tools
from mcp_notes.tools import search as search_tools


def test_import_all_ops_without_mcp():
    code = """
import importlib, pkgutil, sys
import mcp_notes.ops
for module in pkgutil.iter_modules(mcp_notes.ops.__path__):
    importlib.import_module('mcp_notes.ops.' + module.name)
assert 'mcp' not in sys.modules
assert 'mcp_notes.app' not in sys.modules
assert 'mcp_notes.tools' not in sys.modules
"""
    subprocess.run([sys.executable, "-c", code], check=True)


def test_shared_dispatchers_have_the_same_arguments():
    for tool, operation in (
        (search_tools.search_notes, search.search_notes),
        (search_tools.list_notes, search.list_notes),
        (note_tools.read_note, notes.read_note),
        (note_tools.create_note, notes.create_note),
        (note_tools.delete_note, notes.delete_note),
        (glossary_tools.query_glossary, glossary.query_glossary),
        (fact_tools.query_facts, facts.find_facts),
        (fact_tools.edit_fact, facts.update_fact),
        (fact_tools.delete_fact, facts.delete_fact),
        (fact_tools.verify_facts, integrity.verify_facts),
        (fact_tools.revalidate_sources, integrity.revalidate_fact_sources),
        (health_tools.get_status, health.get_status),
        (health_tools.index_notes, health.index_notes),
    ):
        params = dict(inspect.signature(operation).parameters)
        assert params.pop("deps").kind == inspect.Parameter.KEYWORD_ONLY
        # The tools have narrower types, which end up in their schemas.
        assert [(p.name, p.default) for p in inspect.signature(tool).parameters.values()] == [
            (p.name, p.default) for p in params.values()
        ], tool.__name__


async def test_invalid_input_never_prepares_collection():
    getter = AsyncMock(side_effect=AssertionError("unexpected backend access"))
    deps = Deps(mutation_indexer=getter, get_note_service=getter)
    assert (await notes.delete_note("invalid", deps=deps))["error_code"] == "invalid_uuid"
    assert (await facts.add_fact("", "p", "o", deps=deps))["error_code"] == "invalid_input"
    result = await tags.merge_tags(["valid"], "-invalid", deps=deps, dry_run=False)
    assert result["error_code"] == "validation_failed"
    getter.assert_not_awaited()


async def test_operation_owns_collection_guard():
    indexer = MagicMock()
    service = AsyncMock()
    service.create.return_value = Mock(to_dict=lambda: {"id": "1"})
    deps = Deps(
        get_note_service=AsyncMock(return_value=service),
        mutation_indexer=AsyncMock(return_value=indexer),
    )
    assert await notes.create_note("title", "body", deps=deps) == {"id": "1"}
    guard = indexer.collection_operation.return_value
    guard.__aenter__.assert_awaited_once()
    guard.__aexit__.assert_awaited_once()


def index_deps(status, fact_counts, glossary_result):
    """Dependencies whose three indexers report these results."""
    note_indexer = MagicMock(index_all=AsyncMock(return_value=status))
    fact_indexer = Mock(index_all=AsyncMock(return_value=fact_counts))
    glossary_indexer = Mock(index_all=AsyncMock(side_effect=[glossary_result]))
    getter = AsyncMock(return_value=note_indexer)
    deps = Deps(
        get_indexer=getter,
        mutation_indexer=getter,
        get_fact_indexer=AsyncMock(return_value=fact_indexer),
        get_glossary_store=lambda: Mock(count=lambda: 9),
        get_glossary_indexer=AsyncMock(return_value=glossary_indexer),
    )
    return deps, (note_indexer, fact_indexer, glossary_indexer)


@pytest.mark.parametrize("force", [False, True])
@pytest.mark.parametrize(
    ("notes_healthy", "failed", "healthy"), [(True, 0, True), (False, 0, False), (True, 1, False)]
)
async def test_index_reports_every_store(force, notes_healthy, failed, healthy):
    status = IndexStatus(total_notes=1, indexed_notes=1, index_healthy=notes_healthy)
    counts = {"total": 5, "indexed": 2, "failed": failed}
    deps, indexers = index_deps(status, counts, 4)
    result = await health.index_notes(force, deps=deps)
    for indexer in indexers:
        indexer.index_all.assert_awaited_once_with(force=force)
    assert result == {
        "notes": status.model_dump(mode="json"),
        # What was up to date is not among the indexed ones, which is healthy.
        "facts": counts,
        "glossary": {"total": 9, "indexed": 4},
        "index_healthy": healthy,
    }


async def test_index_stops_at_an_outage():
    """The other passes would wait for the same service in turn."""
    status = IndexStatus(total_notes=2, indexed_notes=0, index_healthy=False, error="down")
    deps, (_, fact_indexer, glossary_indexer) = index_deps(status, {}, 0)
    result = await health.index_notes(deps=deps)
    fact_indexer.index_all.assert_not_awaited()
    glossary_indexer.index_all.assert_not_awaited()
    assert (result["facts"], result["glossary"], result["index_healthy"]) == (None, None, False)
    assert result["notes"]["error"] == "down"


async def test_index_reports_what_was_done_before_the_glossary_failed():
    status = IndexStatus(total_notes=1, indexed_notes=1, index_healthy=True)
    outage = EmbeddingUnavailableError("http://embeddings.invalid", 60, "service unavailable")
    deps, _ = index_deps(status, {"total": 1, "indexed": 1, "failed": 0}, outage)
    result = await health.index_notes(deps=deps)
    assert result["facts"]["indexed"] == 1
    assert result["glossary"] == {"total": 9, "error": "service unavailable"}
    assert result["index_healthy"] is False


async def test_set_glossary_entry_creates_then_updates(tmp_path):
    store = GlossaryStore(db_path=tmp_path / "glossary.db")
    deps = Deps(
        get_glossary_store=lambda: store,
        get_integrity_manager=Mock(),
        get_glossary_indexer=AsyncMock(),
        mutation_indexer=AsyncMock(return_value=MagicMock()),
    )
    created = await glossary.set_glossary_entry(
        "API", expansion="Interface", definition="Definition", aliases=["port"], deps=deps
    )
    assert created["term"] == "API" and created["domain"] is None
    updated = await glossary.set_glossary_entry("port", domain="software", deps=deps)
    assert updated["id"] == created["id"] and updated["definition"] == "Definition"
    renamed = await glossary.set_glossary_entry(
        created["id"], term="REST", domain=None, aliases=None, deps=deps
    )
    assert (renamed["term"], renamed["domain"], renamed["aliases"]) == ("REST", None, [])

    missing = await glossary.set_glossary_entry("new", expansion="Only", deps=deps)
    assert missing["error_code"] == "invalid_input"
    for term_or_id, fields in (("new", {"term": "other"}), (str(uuid4()), {})):
        result = await glossary.set_glossary_entry(
            term_or_id, expansion="E", definition="D", **fields, deps=deps
        )
        assert result["error_code"] == "glossary_not_found"
    assert len(store.list_all()) == 1
    store.close()


@pytest.mark.parametrize("store_name", ["_fact_store", "_glossary_store"])
def test_sync_cleanup_closes_open_stores(monkeypatch, store_name):
    from mcp_notes import singletons  # noqa: PLC0415

    singleton = Mock()
    monkeypatch.setattr(singletons, store_name, singleton)
    singletons.cleanup_sync_resources()
    singleton.get_if_initialized.return_value.close.assert_called_once_with()
    singleton.reset.assert_called_once_with()


def test_cleanup_closes_git_and_resets_stores_after_failure(monkeypatch, tmp_path):
    from mcp_notes import singletons  # noqa: PLC0415
    from mcp_notes.storage.git import GitManager  # noqa: PLC0415

    manager = GitManager(tmp_path)
    manager.close()
    assert not (tmp_path / ".git").exists()
    repo = Mock()
    manager._repo = repo
    fact_store, glossary_store = Mock(), Mock()
    fact_store.close.side_effect = RuntimeError("close failed")
    instances = {
        "_git_manager": manager,
        "_fact_store": fact_store,
        "_glossary_store": glossary_store,
    }
    for name, instance in instances.items():
        monkeypatch.setattr(singletons, name, Mock(get_if_initialized=Mock(return_value=instance)))
    with pytest.raises(RuntimeError, match="close failed"):
        singletons.cleanup_sync_resources()
    for name in instances:
        getattr(singletons, name).reset.assert_called_once_with()
    fact_store.close.assert_called_once_with()
    glossary_store.close.assert_called_once_with()
    assert manager._repo is None
    manager.close()
    repo.close.assert_called_once_with()


@pytest.fixture
def note_store(tmp_path):
    store = NoteStore(tmp_path / "root")
    store.ensure_directories()
    return store


def hit(note_id, kind="note", score=0.5):
    now = datetime.now(UTC)
    note = NoteSummary(id=note_id, title="Indexed title", created=now, modified=now)
    return SearchResult(note=note, score=score, result_type=kind)


def engine_deps(results, degraded=False, **getters):
    """Dependencies whose search engine finds these results."""
    found = SearchResults(results)
    found.degraded = degraded
    engine = Mock(search=AsyncMock(return_value=found), find_similar=AsyncMock(return_value=found))
    return engine, Deps(get_search=AsyncMock(return_value=engine), **getters)


async def test_search_hits_are_flat_and_name_the_current_file(note_store):
    note = note_store.create("Title", "Body")
    moved = note_store.create("Moved", "Body")
    foreign = uuid4()
    # Moved outside the store, which leaves a stale path in its index
    old = note_store.get_note_path(moved.id)
    new = old.with_name("renamed-" + old.name)
    old.rename(new)
    engine, deps = engine_deps(
        [hit(note.id), hit(moved.id, "chunk", 0.4), hit(foreign, score=0.3)],
        get_store=lambda: note_store,
    )
    result = await search.search_notes("text", deps=deps)
    assert set(result) == {"results", "truncated", "notes"}
    assert (result["truncated"], result["notes"]) == (False, [])
    assert [(h["id"], h["path"], h["score"], h["result_type"]) for h in result["results"]] == [
        (str(note.id), str(note.path), 0.5, "note"),
        (str(moved.id), str(new), 0.4, "chunk"),
        # Another notes directory can share the collection.
        (str(foreign), None, 0.3, "note"),
    ]
    assert set(result["results"][0]) == {
        *("id", "title", "path", "tags", "category", "created", "modified", "excerpt"),
        *("score", "highlights", "result_type"),
    }


@pytest.mark.parametrize("query", ["tag:red", "body tag:red", None])
async def test_foreign_hits_never_name_a_local_note_with_the_same_id(
    query, tmp_notes_dir, offline_collection, tmp_path, monkeypatch
):
    from mcp_notes.indexing.indexer import NoteIndexer
    from mcp_notes.singletons import get_indexer, get_store

    monkeypatch.setenv("VECTOR_COLLECTION_NAME", "shared-notes")
    clear_service_settings_cache()
    local = get_store()
    source = local.create("Source", "body")
    await (await get_indexer()).index_note(source.id)
    other = NoteStore(tmp_path / "other")
    red = other.create("Red", "body", tags=["red"])
    foreign = NoteIndexer(other)
    await foreign.index_note(red.id)
    try:
        local.create("Blue", "body", tags=["blue"], note_id=red.id)

        args = {"query": query} if query else {"similar_to": str(source.id)}
        hits = (await search.search_notes(**args))["results"]
        assert hits and all(hit["title"] == "Red" for hit in hits)
        assert all(hit["path"] is None and "notes_root" not in hit for hit in hits)
        assert (await search.search_notes(**args, files=True))["results"] == []
        assert (await search.search_notes("title:source", files=True))["results"] == [
            str(source.path)
        ]
    finally:
        foreign.global_vocab.unregister_codebase(foreign.codebase_id)


@pytest.mark.parametrize("hand_named", [False, True])
async def test_replaced_file_is_not_a_search_match(note_store, hand_named, monkeypatch):
    original = note_store.create("Original", "body")
    path = original.path
    if hand_named:
        path = path.rename(path.with_name("plain.md"))
        note_store.uuid_index.rebuild()
    path.write_text(original.content.replace(str(original.id), str(uuid4())))
    monkeypatch.setattr(note_store.uuid_index, "rebuild", Mock(side_effect=AssertionError))
    _, deps = engine_deps([hit(original.id)], get_store=lambda: note_store)
    result = await search.search_notes("body", deps=deps)
    assert result["results"][0]["path"] is None
    assert (await search.search_notes("body", files=True, deps=deps))["results"] == []


@pytest.mark.parametrize("arguments", [{"query": "text"}, {"similar_to": str(uuid4())}])
async def test_search_reports_that_more_was_found(note_store, monkeypatch, arguments):
    monkeypatch.setattr(settings, "search_limit_default", 2)
    engine, deps = engine_deps([hit(uuid4()) for _ in range(3)], get_store=lambda: note_store)
    result = await search.search_notes(**arguments, deps=deps)
    assert (len(result["results"]), result["truncated"]) == (2, True)
    call = engine.search if "query" in arguments else engine.find_similar
    assert call.await_args.kwargs["limit"] == 3
    result = await search.search_notes(**arguments, limit=3, deps=deps)
    assert (len(result["results"]), result["truncated"]) == (3, False)
    # The most that the index is asked for, whatever the caller wants
    await search.search_notes(**arguments, limit=1000, deps=deps)
    assert call.await_args.kwargs["limit"] == 101


async def test_nothing_similar_differs_from_an_unknown_note(note_store):
    _, deps = engine_deps([], get_store=lambda: note_store)
    note = note_store.create("Title", "Body")
    result = await search.search_notes(similar_to=str(note.id), deps=deps)
    assert result == {"results": [], "truncated": False, "notes": []}
    result = await search.search_notes(similar_to=str(uuid4()), deps=deps)
    assert result["error_code"] == "note_not_found"


@pytest.mark.parametrize("similar", [False, True])
@pytest.mark.parametrize(("limit", "truncated"), [(1, True), (2, False)])
async def test_file_search_limits_distinct_paths(
    note_store, similar, limit, truncated, monkeypatch
):
    source, one, two = [note_store.create(title, "body") for title in ("Source", "One", "Two")]
    # A stale or shared index can rank many notes without a local file first.
    hits = [hit(uuid4()) for _ in range(8)] + [hit(one.id), hit(one.id, "chunk"), hit(two.id)]
    engine, deps = engine_deps([], get_store=lambda: note_store)
    find = engine.find_similar if similar else engine.search
    locate = Mock(wraps=note_store.locate)
    monkeypatch.setattr(note_store, "locate", locate)
    monkeypatch.setattr(note_store.uuid_index, "rebuild", Mock(side_effect=AssertionError))

    def ranked(*args, limit, **kwargs):
        results = SearchResults(hits[:limit])
        results.degraded = not similar
        return results

    find.side_effect = ranked
    monkeypatch.setattr(search_tools, "get_search", deps.get_search)
    monkeypatch.setattr(search_tools, "get_store", deps.get_store)
    query = {"similar_to": str(source.id)} if similar else {"query": "body"}
    assert await search_tools.search_notes(**query, files=True, limit=limit) == {
        "results": [str(one.path), str(two.path)][:limit],
        "truncated": truncated,
        "notes": [] if similar else [search.KEYWORDS_ONLY],
    }
    assert locate.call_count == len({h.note.id for h in hits})
    if not similar:
        assert all(call.kwargs["mode"] == "note" for call in find.await_args_list)


@pytest.mark.parametrize("results", [[], [hit(uuid4())]])
async def test_search_says_that_it_compared_keywords_only(note_store, tmp_path, results):
    """Also without results, which semantic search would probably have found."""
    glossary_store = GlossaryStore(db_path=tmp_path / "glossary.db")
    fact_store = FactStore(db_path=tmp_path / "facts.db")
    _, deps = engine_deps(
        results,
        degraded=True,
        get_store=lambda: note_store,
        get_glossary_store=lambda: glossary_store,
        get_fact_store=lambda: fact_store,
    )
    for result in (
        await search.search_notes("text", deps=deps),
        await glossary.query_glossary("text", deps=deps),
        await facts.find_facts("text", deps=deps),
    ):
        assert result["notes"] == [search.KEYWORDS_ONLY]
    glossary_store.close()
    fact_store.close()


@pytest.mark.parametrize(
    ("after", "before", "expected"),
    [
        ("2024-01-02", None, (datetime(2024, 1, 2, tzinfo=UTC), None)),
        ("2024-01-02T03:04:05+01:00", None, ("2024-01-02T03:04:05+01:00", None)),
        (None, "2024-01-02T03:04:05Z", (None, datetime(2024, 1, 2, 3, 4, 5, tzinfo=UTC))),
    ],
)
async def test_search_passes_valid_dates_on(note_store, after, before, expected):
    engine, deps = engine_deps([], get_store=lambda: note_store)
    await search.search_notes(after=after, before=before, deps=deps)
    expected = [datetime.fromisoformat(d) if isinstance(d, str) else d for d in expected]
    assert [engine.search.await_args.kwargs[name] for name in ("after", "before")] == expected


async def test_arguments_cannot_widen_inline_date_filters(note_store):
    engine, deps = engine_deps([], get_store=lambda: note_store)
    query = "after:2024-04-01 before:2024-05-01"
    await search.search_notes(query, after="2024-01-01", before="2025-01-01", deps=deps)
    assert engine.search.await_args.kwargs["after"] == datetime(2024, 4, 1, tzinfo=UTC)
    assert engine.search.await_args.kwargs["before"] == datetime(2024, 5, 1, tzinfo=UTC)
    result = await search.search_notes(query, after="2024-05-01", before="2025-01-01", deps=deps)
    assert result["error_code"] == "invalid_input"
    engine.search.assert_awaited_once()


@pytest.mark.parametrize(
    ("value", "valid"),
    [("1", True), ("100", True), ("0", False), ("-1", False), ("101", False), ("ten", False)],
)
def test_default_search_limit_is_one_that_the_tools_accept(monkeypatch, value, valid):
    """It applies as it is if a search has no limit."""
    monkeypatch.setenv("NOTES_SEARCH_LIMIT_DEFAULT", value)
    if valid:
        assert NotesSettings().search_limit_default == int(value)
    else:
        with pytest.raises(ValidationError, match="search_limit_default"):
            NotesSettings()


async def test_glossary_hits_are_the_current_entries(tmp_path):
    store = GlossaryStore(db_path=tmp_path / "glossary.db")
    definition = "A long definition. " * 50
    entry = store.create("API", "Interface", definition, "software", ["port"])
    deleted = store.create("OLD", "Old", "Deleted while the index was unavailable")
    store.delete(deleted.id)
    engine, deps = engine_deps(
        [hit(entry.id, "glossary"), hit(deleted.id, "glossary")], get_glossary_store=lambda: store
    )
    result = await glossary.query_glossary("interface", domain="software", limit=2, deps=deps)
    assert engine.search.await_args.kwargs["domain"] == "software"
    assert result == {
        "results": [
            {
                "id": str(entry.id),
                "term": "API",
                "expansion": "Interface",
                "definition": definition,
                "domain": "software",
                "aliases": ["port"],
                "created": entry.created.isoformat(),
                "modified": entry.modified.isoformat(),
                "score": 0.5,
            }
        ],
        "truncated": False,
        "notes": [],
    }
    store.close()


async def test_fact_hits_are_the_current_facts(tmp_path):
    store = FactStore(db_path=tmp_path / "facts.db")
    fact = store.create(
        "Ada", "works_at", "Lab", "person", "place", "as engineer", 0.5, date(2024, 1, 1)
    )
    _, deps = engine_deps(
        [hit(fact.id, "fact"), hit(uuid4(), "fact")], get_fact_store=lambda: store
    )
    result = await facts.find_facts("who works where", limit=1, deps=deps)
    assert result["truncated"] is False
    (found,) = result["results"]
    assert found == {**store.read(fact.id).to_dict(), "score": 0.5}
    assert {key: found[key] for key in ("id", "subject", "object", "context", "confidence")} == {
        "id": str(fact.id),
        "subject": "Ada",
        "object": "Lab",
        "context": "as engineer",
        "confidence": 0.5,
    }
    assert (found["valid_from"], found["valid_to"]) == ("2024-01-01", None)
    assert (found["subject_type"], found["object_type"]) == ("person", "place")
    store.close()


@pytest.mark.parametrize("kind", ["fact", "glossary"])
@pytest.mark.parametrize(
    ("indexed", "limit", "expected", "truncated"),
    [
        ("x1", 1, "1", False),
        ("x12", 1, "1", True),
        ("1x2", 1, "1", True),
        ("1x", 1, "1", False),
        ("xxxxxxxxxx12", 2, "12", False),
        ("xxxxxxxxxx12", 1, "1", True),
        ("xxxx", 1, "", False),
        ("", 1, "", False),
    ],
)
async def test_deleted_records_make_room_for_others(
    tmp_path, kind, indexed, limit, expected, truncated
):
    """The index still finds what (x) was deleted while it was unavailable."""
    if kind == "fact":
        store = FactStore(db_path=tmp_path / "facts.db")
        ids = {name: store.create("Project", "uses", name).id for name in "12"}
        find, field = facts.find_facts, "object"
    else:
        store = GlossaryStore(db_path=tmp_path / "glossary.db")
        ids = {name: store.create(name, "Expansion", "Definition").id for name in "12"}
        find, field = glossary.query_glossary, "term"
    hits = [hit(ids.get(name, uuid4()), kind) for name in indexed]
    engine = Mock(search=AsyncMock(side_effect=lambda *, limit, **_: SearchResults(hits[:limit])))
    getters = {f"get_{kind}_store": lambda: store, "get_search": AsyncMock(return_value=engine)}

    result = await find("text", limit=limit, deps=Deps(**getters))

    assert "".join(record[field] for record in result["results"]) == expected
    assert result["truncated"] is truncated
    store.close()


async def test_lists_say_when_they_are_incomplete(note_store, tmp_path):
    glossary_store = GlossaryStore(db_path=tmp_path / "glossary.db")
    for name in ("one", "two"):
        note_store.create(name, "Body", tags=["tag"], category="category")
        glossary_store.create(name, name, name)
    deps = Deps(get_store=lambda: note_store, get_glossary_store=lambda: glossary_store)
    for listing in (search.list_notes, glossary.list_glossary):
        for limit, count, truncated in ((1, 1, True), (2, 2, False)):
            result = await listing(limit=limit, deps=deps)
            assert (len(result["results"]), result["truncated"]) == (count, truncated)
    listed = (await search.list_notes(deps=deps))["results"]
    assert {note["path"] for note in listed} == {str(n.path) for n in note_store.list_all()}
    for listing, key, name in (
        (tags.list_tags, "name", "tag"),
        (categories.list_categories, "path", "category"),
    ):
        assert await listing(deps=deps) == {
            "results": [{key: name, "count": 2}],
            "truncated": False,
            "notes": [],
        }
    glossary_store.close()


async def test_several_notes_by_id_or_path(note_store, monkeypatch, tmp_path):
    first = note_store.create("First", "Body", category="work/projects")
    second = note_store.create("Second", "Body")
    backup = tmp_path / first.path.name
    backup.write_text(first.path.read_text())
    deps = Deps(get_store=lambda: note_store)
    read = partial(notes.read_notes, deps=deps)

    # One is returned as read_note returns it, whatever names it.
    one = await notes.read_note(str(first.id), deps=deps)
    assert one["path"] == str(first.path)
    monkeypatch.chdir(note_store.notes_dir / "work")
    for target in (
        str(first.id).upper(),
        str(first.path),
        f"projects/{first.path.name}",
        f"work/projects/{first.path.name}",
        f"notes/work/projects/{first.path.name}",
    ):
        assert await read([target]) == one
    result = await read([str(second.path), str(first.id), str(first.path)])
    assert [note["title"] for note in result["results"]] == ["Second", "First"]

    # A copy is not the note, although it has the ID in its name or text.
    copy = note_store.notes_dir / "copy.md"
    copy.write_text(first.path.read_text())
    for target in (str(backup), str(copy), str(note_store.notes_dir / "work"), "First", ""):
        assert (await read([str(second.id), target]))["error_code"] == "invalid_input"
    unknown = str(uuid4())
    assert (await read([str(first.id), unknown]))["error_code"] == "note_not_found"

    # The same relative path can lead to different notes from different places.
    other = str(uuid4())
    for note_id, directory in ((str(uuid4()), "."), (other, "work")):
        text = first.path.read_text().replace(str(first.id), note_id)
        (note_store.notes_dir / directory / "note.md").write_text(text)
    assert (await notes.resolve_note("work/note.md", deps=deps)) == {"id": other}
    result = await notes.resolve_note("note.md", deps=deps)
    assert result["error_code"] == "invalid_input" and "Ambiguous" in result["message"]


@pytest.mark.parametrize("copy", [Path.hardlink_to, lambda new, old: shutil.copy(old, new)])
async def test_a_file_elsewhere_never_stands_for_the_note(note_store, monkeypatch, tmp_path, copy):
    """Deleting a backup by its name would delete the original."""
    plain, nested = (note_store.create("Title", "Body", category=c) for c in (None, "work"))
    backup = tmp_path / "backup"
    targets = []
    for note in (plain, nested):
        # As seen from the notes directory and from its parent
        for root in (note_store.notes_dir, note_store.base_dir):
            targets.append(str(note.path.relative_to(root)))
            (backup / targets[-1]).parent.mkdir(parents=True, exist_ok=True)
            copy(backup / targets[-1], note.path)
    inside = note_store.notes_dir / "inside.md"
    copy(inside, plain.path)
    monkeypatch.chdir(backup)
    service = Mock()
    deps = Deps(get_store=lambda: note_store, get_note_service=AsyncMock(return_value=service))

    for target in (*targets, str(backup / targets[0]), str(inside)):
        result = await notes.delete_notes([target], deps=deps)
        assert result["error_code"] == "invalid_input" and target in result["message"]
        assert await notes.resolve_note(target, deps=deps) == result
    service.delete.assert_not_called()

    # From elsewhere, the same relative paths do name the notes.
    monkeypatch.chdir(tmp_path)
    ids = [(await notes.resolve_note(target, deps=deps))["id"] for target in targets]
    assert ids == [str(plain.id)] * 2 + [str(nested.id)] * 2


async def test_deleting_several_notes_is_all_or_nothing(note_store):
    service = Mock(delete=AsyncMock(return_value=Mock(success=True)))
    indexer = MagicMock()
    deps = Deps(
        get_store=lambda: note_store,
        get_note_service=AsyncMock(return_value=service),
        mutation_indexer=AsyncMock(return_value=indexer),
    )
    ids = [str(note_store.create(name, "Body").id) for name in ("one", "two")]
    unknown = str(uuid4())
    result = await notes.delete_notes([ids[0], unknown], deps=deps)
    assert result["error_code"] == "note_not_found" and unknown in result["message"]
    service.delete.assert_not_awaited()

    assert await notes.delete_notes([ids[0]], deps=deps) == {"success": True, "deleted_id": ids[0]}
    result = await notes.delete_notes([*ids, ids[0]], deps=deps)
    assert [note["deleted_id"] for note in result["results"]] == ids

    # If the second one fails, say that the first is gone.
    service.delete.side_effect = [Mock(success=True), TimeoutError("no lock")]
    result = await notes.delete_notes(ids, deps=deps)
    assert result["message"] == f"no lock (already deleted: {ids[0]})"


async def test_changes_bound_how_long_they_wait_for_an_embedding(tmp_path, monkeypatch):
    """They hold the collection lock, and someone waits for them."""
    monkeypatch.setenv("VECTOR_EMBEDDING_DOCUMENT_RETRY_TIMEOUT_SECONDS", "600")
    clear_service_settings_cache()
    assert settings.interactive_retry_timeout == 30.0
    glossary_store = GlossaryStore(db_path=tmp_path / "glossary.db")
    fact_store = FactStore(db_path=tmp_path / "facts.db")
    summary = Mock(id=uuid4(), title="Title", tags=["old"], category="old")
    store = MagicMock(list_all=Mock(return_value=[summary]))
    note_indexer = MagicMock(index_all=AsyncMock(), index_note=AsyncMock())
    fact_indexer, glossary_indexer = AsyncMock(), AsyncMock()
    getter = AsyncMock(return_value=note_indexer)
    deps = Deps(
        get_store=lambda: store,
        get_git=MagicMock(),
        get_indexer=getter,
        mutation_indexer=getter,
        get_fact_store=lambda: fact_store,
        get_fact_indexer=AsyncMock(return_value=fact_indexer),
        get_glossary_store=lambda: glossary_store,
        get_glossary_indexer=AsyncMock(return_value=glossary_indexer),
    )
    fact = await facts.add_fact("A", "knows", "B", deps=deps)
    await facts.add_facts_batch([{"subject": "C", "predicate": "is", "object": "D"}], deps=deps)
    await facts.update_fact(fact["id"], context="new", deps=deps)
    await glossary.add_glossary_entry("API", "Interface", "Definition", deps=deps)
    await glossary.update_glossary_entry("API", definition="New", deps=deps)
    await tags.merge_tags(["old"], "new", dry_run=False, deps=deps)
    await categories.move_category("old", "new", dry_run=False, deps=deps)
    await versioning.restore_note_version(str(summary.id), "abc", deps=deps)
    for call, count in (
        (fact_indexer.index_fact, 3),
        (glossary_indexer.index_entry, 2),
        (note_indexer.index_all, 2),
        (note_indexer.index_note, 1),
    ):
        assert [c.kwargs for c in call.await_args_list] == [{"retry_timeout": 30.0}] * count

    # A budget that is configured to be shorter still applies.
    monkeypatch.setenv("VECTOR_EMBEDDING_DOCUMENT_RETRY_TIMEOUT_SECONDS", "3")
    clear_service_settings_cache()
    assert settings.interactive_retry_timeout == 3.0
    glossary_store.close()
    fact_store.close()


async def test_batch_reports_the_reason_and_id_of_every_row(tmp_path):
    store = FactStore(db_path=tmp_path / "facts.db")
    indexer = AsyncMock()
    deps = Deps(
        get_fact_store=lambda: store,
        get_fact_indexer=AsyncMock(return_value=indexer),
        mutation_indexer=AsyncMock(return_value=MagicMock()),
    )
    row = {"subject": "A", "predicate": "knows", "object": "B"}
    known = store.create("A", "knows", "B")
    bad = {
        "subject cannot be empty": {**row, "subject": " "},
        "object must be a string": {**row, "object": 1},
        "predicate exceeds maximum length of 1000 characters": {**row, "predicate": "p" * 1001},
        "Missing required field(s): predicate, object": {"subject": "A"},
        "Unknown field(s): confidnce": {**row, "confidnce": 0.5},
        "context must be a string": {**row, "context": ["a"]},
        "source_id requires source_type": {**row, "source_id": str(uuid4())},
        "Invalid source_id UUID: 5": {**row, "source_type": "note", "source_id": 5},
    }
    result = await facts.add_facts_batch([row, {**row, "object": " C "}, *bad.values()], deps=deps)
    assert (result["added"], result["duplicates"]) == (1, 1)
    assert [error["error"] for error in result["errors"]] == list(bad)
    assert [error["index"] for error in result["errors"]] == list(range(2, 2 + len(bad)))
    duplicate, added = result["results"]
    assert duplicate == {"index": 0, "id": str(known.id), "status": "duplicate"}
    assert (added["index"], added["status"]) == (1, "added")
    assert store.read(UUID(added["id"])).object_value == "C"

    # Nothing is left to report on if no row is valid.
    result = await facts.add_facts_batch(list(bad.values()), deps=deps)
    assert result["error_code"] == "invalid_input"
    assert result["message"].startswith("row 0: subject cannot be empty; row 1: object must")
    assert [error["error"] for error in result["details"]["errors"]] == list(bad)
    assert store.count() == 2
    assert (await facts.add_facts_batch([], deps=deps))["error_code"] == "invalid_input"
    store.close()


async def test_batch_indexing_stops_at_an_outage(tmp_path, caplog):
    store = FactStore(db_path=tmp_path / "facts.db")
    indexer = AsyncMock()
    indexer.index_fact.side_effect = [
        RuntimeError("rejected"),
        EmbeddingUnavailableError("http://embeddings.invalid", 60, "service unavailable"),
    ]
    deps = Deps(
        get_fact_store=lambda: store,
        get_fact_indexer=AsyncMock(return_value=indexer),
        mutation_indexer=AsyncMock(return_value=MagicMock()),
    )
    rows = [{"subject": str(i), "predicate": "is", "object": "number"} for i in range(4)]
    assert (await facts.add_facts_batch(rows, deps=deps))["added"] == 4
    assert indexer.index_fact.await_count == 2
    assert "Failed to index 3 facts: service unavailable" in caplog.text
    store.close()


@pytest.fixture
def cited(tmp_path):
    """A store with two facts from a modified note and one from a current document."""
    store = FactStore(db_path=tmp_path / "facts.db")
    note = FactSource(source_type=SourceType.NOTE, source_id=uuid4())
    document = FactSource(source_type=SourceType.DOCUMENT, source_path="a.pdf")
    stale = [store.create("Project", "uses", name, source=note) for name in ("A", "B")]
    ids = [fact.id for fact in (*stale, store.create("Project", "uses", "C", source=document))]
    SourceIntegrityManager(store).mark_note_modified(note.source_id)

    def statuses():
        return [store.read(fact_id).sources[0].status.value for fact_id in ids]

    assert statuses() == ["modified", "modified", "active"]
    yield SimpleNamespace(store=store, stale=stale, note_id=note.source_id, statuses=statuses)
    store.close()


def cited_deps(cited, guard, fact_indexer):
    indexer = MagicMock(collection_operation=guard)
    return Deps(
        get_fact_store=lambda: cited.store,
        get_integrity_manager=lambda: SourceIntegrityManager(cited.store),
        get_fact_indexer=AsyncMock(return_value=fact_indexer),
        mutation_indexer=AsyncMock(return_value=indexer),
    )


@pytest.mark.parametrize("selector", ["fact_id", "source_id", "source_type"])
async def test_revalidated_facts_are_indexed_under_the_guard(cited, selector):
    """An index pass that runs meanwhile would write the old status after the new one."""
    events = []

    @asynccontextmanager
    async def guard():
        events.append(("locked", cited.statuses()))
        yield
        events.append(("unlocked", cited.statuses()))

    async def index_fact(fact, *, retry_timeout):
        assert retry_timeout == settings.interactive_retry_timeout
        events.append((fact.id, fact.sources[0].status.value))

    deps = cited_deps(cited, guard, Mock(index_fact=index_fact))
    value = {"fact_id": cited.stale[0].id, "source_id": cited.note_id, "source_type": "note"}
    selected = cited.stale[:1] if selector == "fact_id" else cited.stale
    after = ["active", "modified" if selector == "fact_id" else "active", "active"]

    result = await integrity.revalidate_fact_sources(**{selector: str(value[selector])}, deps=deps)

    assert result == {"revalidated_count": len(selected)}
    assert events[0] == ("locked", ["modified", "modified", "active"])
    assert sorted(events[1:-1], key=str) == sorted(((f.id, "active") for f in selected), key=str)
    assert events[-1] == ("unlocked", after)

    # There is nothing to index if every source was current already.
    events.clear()
    await integrity.revalidate_fact_sources(**{selector: str(value[selector])}, deps=deps)
    assert [event for event, _ in events] == ["locked", "unlocked"]


@pytest.mark.parametrize("locked", [False, True])
@pytest.mark.parametrize(
    "outage", [QdrantConnectionError("down"), EmbeddingUnavailableError("url", 60, "down")]
)
async def test_revalidation_survives_an_outage(cited, locked, outage):
    """What was checked is stored, and the result says that the index lags behind."""

    @asynccontextmanager
    async def guard():
        if not locked:
            raise outage
        yield

    fact_indexer = AsyncMock()
    fact_indexer.index_fact.side_effect = outage
    deps = cited_deps(cited, guard, fact_indexer)
    result = await integrity.revalidate_fact_sources(source_type="note", deps=deps)
    assert result == {"revalidated_count": 2, "notes": [integrity.INDEX_OUTDATED]}
    assert cited.statuses() == ["active"] * 3
    # The next fact would fail too.
    assert fact_indexer.index_fact.await_count == locked


async def test_revalidation_waits_for_an_index_pass(cited):
    """If the lock stays taken, something may be writing the old status right now."""
    deps = cited_deps(cited, Mock(side_effect=TimeoutError("lock")), AsyncMock())
    with pytest.raises(TimeoutError):
        await integrity.revalidate_fact_sources(source_type="note", deps=deps)
    assert cited.statuses() == ["modified", "modified", "active"]


@pytest.mark.parametrize("blank", ["", "  "])
async def test_blank_selector_does_not_widen_a_revalidation(cited, blank):
    deps = cited_deps(cited, Mock(side_effect=AssertionError("not checked")), AsyncMock())
    for arguments in (
        {"source_id": blank, "source_type": "note"},
        {"source_id": str(cited.note_id), "source_type": blank},
        {"fact_id": blank},
        {"fact_id": blank, "source_type": "note"},
    ):
        result = await integrity.revalidate_fact_sources(**arguments, deps=deps)
        assert result["error_code"] == "invalid_input" and "cannot be empty" in result["message"]
    assert cited.statuses() == ["modified", "modified", "active"]


async def test_revalidation_reaches_the_stored_vectors(tmp_notes_dir, offline_collection):
    """The points of the facts say whether a source is stale, for filters on it."""
    note = await notes.create_note("Source", "Project uses Library")
    source = {"source_type": "note", "source_id": note["id"]}
    fact = await facts.add_fact("Project", "uses", "Library", **source)
    get_integrity_manager().mark_note_modified(UUID(source["source_id"]))
    await health.index_notes()

    async def flagged():
        (collection,) = (await offline_collection.get_collections()).collections
        points, _ = await offline_collection.scroll(collection.name, limit=100)
        payloads = [point.payload for point in points if point.payload.get("type") == "fact"]
        return [(payload["fact_id"], payload["has_modified_source"]) for payload in payloads]

    assert await flagged() == [(fact["id"], True)]
    result = await integrity.revalidate_fact_sources(source_id=source["source_id"])
    assert result == {"revalidated_count": 1}
    assert await flagged() == [(fact["id"], False)]


async def test_blank_strings_clear_fact_metadata(tmp_path):
    store = FactStore(db_path=tmp_path / "facts.db")
    deps = Deps(
        get_fact_store=lambda: store,
        get_fact_indexer=AsyncMock(),
        mutation_indexer=AsyncMock(return_value=MagicMock()),
    )
    fact = store.create("A", "is", "B", context="old", valid_from=date(2024, 1, 1))
    result = await facts.update_fact(str(fact.id), context="", valid_from="", deps=deps)
    assert (result["context"], result["valid_from"]) == (None, None)
    store.close()


@pytest.mark.parametrize(
    ("error", "code"),
    [
        (EmbeddingUnavailableError("http://embeddings.invalid", 1), "embedding_service_error"),
        (QdrantConnectionError("down"), "qdrant_error"),
        (sqlite3.OperationalError("locked"), "database_error"),
        (TimeoutError(), "timeout"),
        (ConnectionRefusedError(), "service_unavailable"),
        (PermissionError(), "file_access_error"),
        (ValueError(), "internal_error"),
    ],
)
def test_exceptions_have_codes(error, code):
    assert error_code(error) == code
