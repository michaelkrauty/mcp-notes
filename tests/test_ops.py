"""The CLI and MCP adapters share operations, not transport dependencies."""

import importlib
import inspect
import json
import subprocess
import sys
from datetime import UTC, datetime
from types import SimpleNamespace
from unittest.mock import AsyncMock, MagicMock, Mock
from uuid import uuid4

import pytest

from mcp_notes import server
from mcp_notes.__main__ import EXPECTED_TOOLS
from mcp_notes.models import NoteSummary
from mcp_notes.ops import Deps, facts, health, notes, reports, tags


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


def test_transport_and_operation_arguments_align():
    for name in EXPECTED_TOOLS:
        wrapper = getattr(server, name)
        module = importlib.import_module(wrapper.__module__.replace(".tools.", ".ops."))
        params = dict(inspect.signature(wrapper).parameters)
        if name not in ("add_fact", "update_fact"):
            params.pop("context", None)
        operation = dict(inspect.signature(getattr(module, name)).parameters)
        assert operation.pop("deps").kind == inspect.Parameter.KEYWORD_ONLY
        operation.pop("dry_run", None)
        assert params == operation, name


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


async def test_incremental_index_and_legacy_reindex():
    indexer = MagicMock(index_all=AsyncMock(return_value=Mock()))
    deps = Deps(get_indexer=AsyncMock(return_value=indexer))
    await health.index_notes(deps=deps)
    indexer.index_all.assert_awaited_once_with(force=False)
    await health.reindex_notes(deps=deps)
    indexer.index_all.assert_awaited_with(force=True)


async def test_reports_match_resource_data(monkeypatch):
    now = datetime.now(UTC)
    item = NoteSummary(
        id=uuid4(), title="Example", tags=["one"], category="work", created=now, modified=now
    )
    store = Mock()
    store.list_all.return_value = [item]
    store.count.return_value = 1
    store.get_parse_errors.return_value = [
        SimpleNamespace(path="bad", error_type="yaml", message="invalid")
    ]
    links = Mock()
    links.get_orphan_notes.return_value = [item]
    links.get_all_broken_links.return_value = []
    deps = Deps(get_store=lambda: store, get_links=lambda: links)
    monkeypatch.setattr(server, "get_store", deps.get_store)
    monkeypatch.setattr(server, "get_links", deps.get_links)
    for name in reports.__all__:
        fn = getattr(server, name, None) or getattr(server, name + "_resource")
        resource = json.loads(await fn())
        data = await getattr(reports, name)(deps=deps)
        if name == "get_notes_index":
            assert resource.pop("last_indexed") and data.pop("last_indexed")
        assert data == resource, name
    assert await reports.get_tags(deps=deps) == [{"name": "one", "count": 1}]
    assert (await reports.get_parse_errors(deps=deps))[0]["path"] == "bad"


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
