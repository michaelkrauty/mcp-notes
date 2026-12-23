"""The CLI and MCP adapters share operations, not transport dependencies."""

import inspect
import subprocess
import sys
from unittest.mock import AsyncMock, MagicMock, Mock
from uuid import uuid4

import pytest
from vector_core.glossary import GlossaryStore

from mcp_notes import server
from mcp_notes.ops import Deps, facts, glossary, health, notes, search, tags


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
        (server.search_notes, search.search_notes),
        (server.list_notes, search.list_notes),
        (server.read_note, notes.read_note),
        (server.create_note, notes.create_note),
        (server.delete_note, notes.delete_note),
        (server.query_glossary, glossary.query_glossary),
        (server.query_facts, facts.find_facts),
        (server.get_status, health.get_status),
        (server.index_notes, health.index_notes),
    ):
        params = dict(inspect.signature(operation).parameters)
        assert params.pop("deps").kind == inspect.Parameter.KEYWORD_ONLY
        assert dict(inspect.signature(tool).parameters) == params, tool.__name__


async def test_invalid_input_never_prepares_collection():
    getter = AsyncMock(side_effect=AssertionError("unexpected backend access"))
    deps = Deps(mutation_indexer=getter, get_note_service=getter)
    assert (await notes.delete_note("invalid", deps=deps))["error_code"] == "invalid_uuid"
    assert (await facts.add_fact("", "p", "o", deps=deps))["error_code"] == "invalid_input"
    result = await tags.rename_tag("valid", "-invalid", deps=deps, dry_run=True)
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


@pytest.mark.parametrize("force", [False, True])
@pytest.mark.parametrize(
    ("notes_healthy", "facts_total", "healthy"),
    [(True, 2, True), (False, 2, False), (True, 3, None)],
)
async def test_index_reports_every_store(force, notes_healthy, facts_total, healthy):
    status = Mock(index_healthy=notes_healthy, model_dump=lambda mode: {"total_notes": 1})
    note_indexer = MagicMock(index_all=AsyncMock(return_value=status))
    fact_indexer = Mock(index_all=AsyncMock(return_value={"total": facts_total, "indexed": 2}))
    glossary_indexer = Mock(index_all=AsyncMock(return_value=4))
    getter = AsyncMock(return_value=note_indexer)
    result = await health.index_notes(
        force,
        deps=Deps(
            get_indexer=getter,
            mutation_indexer=getter,
            get_fact_indexer=AsyncMock(return_value=fact_indexer),
            get_glossary_indexer=AsyncMock(return_value=glossary_indexer),
        ),
    )
    for indexer in (note_indexer, fact_indexer, glossary_indexer):
        indexer.index_all.assert_awaited_once_with(force=force)
    assert result == {
        "notes": {"total_notes": 1},
        "facts": {"total": facts_total, "indexed": 2},
        "glossary": {"indexed": 4},
        # Facts already indexed are not counted by an incremental pass.
        "index_healthy": not force if healthy is None else healthy,
    }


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
