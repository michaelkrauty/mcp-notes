"""The test bootstrap isolates persistent data before application imports, and
offline_collection isolates the tool tests that opt in from the vector services."""

import json
import os
import subprocess
import sys
from pathlib import Path
from unittest.mock import AsyncMock, Mock

import pytest
from vector_core import EmbeddingClient, QdrantStorage
from vector_core.settings import settings as vector_settings

from mcp_notes.singletons import get_indexer, get_search
from tests import conftest
from tests.tool_calls import create_note


@pytest.mark.parametrize("opt_in", [False, True])
def test_bootstrap_replaces_ambient_settings_and_cleans_actual_cache_writes(tmp_path, opt_in):
    ambient = tmp_path / "ambient"
    ambient.mkdir()
    sentinel = ambient / "sentinel"
    sentinel.write_text("untouched")
    environment = {k: v for k, v in os.environ.items() if not k.startswith("MCP_NOTES_TEST_")}
    environment.update(
        HOME=str(ambient),
        GIT_DIR=str(ambient),
        https_proxy="http://proxy.invalid",
        VECTOR_CACHE_DIR=str(ambient),
        Vector_Shared_Data_Dir=str(ambient),
        Notes_Dir=str(ambient),
        NOTES_COLLECTION_PREFIX="other",
        Vector_Collection_Name="shared",
        VECTOR_EMBEDDING_CONFIG=str(sentinel),
        VECTOR_EMBEDDING_URL="http://ambient.invalid",
        VECTOR_QDRANT_URL="http://ambient.invalid",
        Vector_Qdrant_Url="http://mixed.invalid",
        Vector_Qdrant_Api_Key="ambient",
        VECTOR_EMBEDDING_API_KEY="ambient",
        Vector_Embedding_Tokenizer_Path=str(sentinel),
        VECTOR_EMBEDDING_DIM="512",
        VECTOR_EMBEDDING_MODEL="ambient",
    )
    if opt_in:
        environment.update(
            MCP_NOTES_TEST_QDRANT_URL="http://qdrant.invalid/",
            MCP_NOTES_TEST_EMBEDDING_URL="http://embedding.invalid/v1/",
            MCP_NOTES_TEST_EMBEDDING_MODEL="selected",
        )
    script = """
import asyncio
import json
import os
from pathlib import Path
from unittest.mock import AsyncMock, Mock
import httpx
enabled = "MCP_NOTES_TEST_QDRANT_URL" in os.environ
httpx.get = Mock(return_value=httpx.Response(200))
httpx.post = Mock(return_value=httpx.Response(200, json={"data": [{"embedding": [0.0] * 64}]}))
from tests.conftest import TEST_DATA_DIR, requires_full_stack
from vector_core import EmbeddingClient
from vector_core.embeddings.global_vocab import GlobalVocabulary
from vector_core.settings import settings
from mcp_notes.settings import settings as notes_settings

assert Path.home() == TEST_DATA_DIR
assert "GIT_DIR" not in os.environ and "https_proxy" not in os.environ
assert notes_settings.collection_prefix == "notes"
for config in (settings, notes_settings):
    assert config.collection_name is None
    assert config.qdrant_api_key is config.embedding_api_key is None
    assert config.embedding_tokenizer_path is None
    assert config.embedding_dim == (64 if enabled else 128)
    assert config.embedding_model == ("selected" if enabled else "")
    assert config.embedding_url == ("http://embedding.invalid" if enabled else "offline://disabled")
    assert config.qdrant_url == ("http://qdrant.invalid" if enabled else "offline://disabled")
assert requires_full_stack.mark.args == (not enabled,)
if enabled:
    httpx.get.assert_called_once_with("http://qdrant.invalid/collections", timeout=2.0)
    httpx.post.assert_called_once_with("http://embedding.invalid/v1/embeddings",
        json={"model": "selected", "input": "probe"}, timeout=10.0)
else:
    httpx.get.assert_not_called()
    httpx.post.assert_not_called()

async def write_cache():
    client = EmbeddingClient(
        model="isolated-cache-proof", dim=128, profile="raw", cache_namespace="proof"
    )
    client.resolve_identity = AsyncMock(return_value=client.configured_identity())
    client._embed_prepared_batch = AsyncMock(return_value=[[1.0] + [0.0] * 127])
    await client.embed_all(["synthetic input"])
    assert client._cache_path.is_file()
    assert client._cache_path.is_relative_to(TEST_DATA_DIR)
    await client.close()

asyncio.run(write_cache())
vocab = GlobalVocabulary.get_instance()
vocab.register_codebase("notes", [{"synthetic"}])
vocab.unregister_codebase("notes")
vocab.close()
assert (settings.cache_dir / "global_vocabulary.db").is_file()
assert settings.cache_dir == TEST_DATA_DIR / "cache"
assert settings.shared_data_dir == TEST_DATA_DIR / "shared"
assert notes_settings.dir == TEST_DATA_DIR / "notes"
assert all(os.environ[key].startswith(str(TEST_DATA_DIR)) for key in (
    "VECTOR_CACHE_DIR", "VECTOR_SHARED_DATA_DIR", "NOTES_DIR"
))
print(json.dumps({"root": str(TEST_DATA_DIR), "cache_written": True}))
"""
    result = subprocess.run(
        [sys.executable, "-c", script],
        env=environment,
        check=False,
        capture_output=True,
        text=True,
        timeout=90,
    )
    assert result.returncode == 0, result.stderr
    proof = json.loads(result.stdout)
    assert proof["cache_written"] is True
    assert not Path(proof["root"]).exists()
    assert list(ambient.iterdir()) == [sentinel]
    assert sentinel.read_text() == "untouched"


def test_session_cleanup_only_retries_owned_collections(monkeypatch):
    """A collection from another pytest run is never ours to sweep."""
    monkeypatch.setattr(conftest, "_TEST_DATA", Mock())
    monkeypatch.setattr(conftest, "_QDRANT_URL", "http://qdrant.invalid")
    monkeypatch.setattr(conftest, "_PENDING_TEST_COLLECTIONS", {"test_owned"})
    delete = AsyncMock()
    monkeypatch.setattr(conftest, "delete_test_collection", delete)
    storage = AsyncMock()
    storage.list_collections.return_value = ["notes_someone_else"]
    storage.get_metadata.return_value = {"codebase_path": "/tmp/pytest-other/notes"}
    monkeypatch.setattr("vector_core.storage.qdrant.QdrantStorage", lambda: storage)

    conftest.pytest_sessionfinish(None, 0)

    delete.assert_awaited_once_with("test_owned")
    storage.delete_collection.assert_not_awaited()
    storage.list_collections.assert_not_awaited()


async def test_offline_collection_indexes_and_searches_without_services(
    tmp_notes_dir, offline_collection
):
    """An opted-in tool call really indexes, into the in-memory database."""
    created = await create_note(title="Offline", content="Indexed without either service.")

    stored = []
    for collection in (await offline_collection.get_collections()).collections:
        points, _ = await offline_collection.scroll(collection.name, limit=100)
        stored.extend(point.payload for point in points)
    assert {p["type"] for p in stored if p.get("note_id") == created["id"]} == {"note", "chunk"}
    assert (await get_indexer()).embedder._embed_prepared_batch.await_count > 0
    # The search engine reads what the indexer wrote through its own handle,
    # on the dense path rather than the sparse-only fallback.
    results = await (await get_search()).search("indexed")
    assert {str(r.note.id) for r in results} == {created["id"]}
    assert not results.degraded


async def test_tools_keep_configured_services_without_offline_opt_in(tmp_notes_dir):
    """Without the opt-in the singletons build clients for the configured
    services, so a requires_full_stack test exercises the real path."""
    for component in (await get_indexer(), await get_search()):
        assert type(component.storage) is QdrantStorage
        assert component.storage.url == vector_settings.qdrant_url
        assert type(component.embedder) is EmbeddingClient
        assert component.embedder.base_url == vector_settings.embedding_url.rstrip("/")
