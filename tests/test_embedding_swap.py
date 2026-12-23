"""Embedding profile scoping and the read-only embedding status tool."""

from unittest.mock import AsyncMock

import pytest
from vector_core.settings import clear_service_settings_cache
from vector_core.storage.embedding_migration import EmbeddingMigrationError

import mcp_notes.indexing.migration as migration_module
from mcp_notes.indexing.indexer import NoteIndexer
from mcp_notes.search.engine import NoteSearchEngine
from mcp_notes.server import create_note
from mcp_notes.settings import settings
from mcp_notes.singletons import get_fact_indexer, get_glossary_indexer, get_indexer
from tests.tool_calls import get_embedding_status

PROFILES = """
active = "default"

[servers]
mcp-notes = "scoped"

[profiles.default]
model = "default-model"

[profiles.scoped]
model = "scoped-model"
dim = 7
cache_namespace = "scoped-v1"
auto_migrate = "never"
inline_migration_max_points = 12
"""


@pytest.fixture
def scoped_profile(tmp_path, monkeypatch):
    path = tmp_path / "embedding.toml"
    path.write_text(PROFILES)
    for name in ("MODEL", "DIM", "CACHE_NAMESPACE", "AUTO_MIGRATE", "INLINE_MIGRATION_MAX_POINTS"):
        monkeypatch.delenv(f"VECTOR_EMBEDDING_{name}", raising=False)
    monkeypatch.delenv("VECTOR_EMBEDDING_PROFILE_NAME", raising=False)
    monkeypatch.setenv("VECTOR_EMBEDDING_CONFIG", str(path))
    clear_service_settings_cache()


@pytest.mark.parametrize("component", [NoteIndexer, NoteSearchEngine])
def test_clients_use_the_notes_profile(tmp_notes_dir, scoped_profile, component):
    assert settings.active_embedding_profile == "scoped"
    embedder = component().embedder
    assert embedder.model == "scoped-model"
    assert embedder.dim == 7
    assert embedder.cache_namespace == "scoped-v1"
    assert embedder.auto_migrate == "never"
    assert embedder.inline_migration_max_points == 12


async def test_glossary_and_facts_share_the_notes_embedder(tmp_notes_dir, scoped_profile):
    embedder = (await get_indexer()).embedder
    assert embedder.model == "scoped-model"
    assert (await get_glossary_indexer()).embedder is embedder
    assert (await get_fact_indexer())._embedder is embedder


async def swap_model(monkeypatch, name: str) -> NoteIndexer:
    """Give the indexer singleton an unbound client for another model."""
    indexer = await get_indexer()
    old = indexer.embedder
    client = type(old)(
        base_url="http://offline.invalid",
        model=name,
        dim=old.dim,
        profile="raw",
        cache_namespace="offline",
        auto_migrate="never",
    )
    client.resolve_identity = AsyncMock(return_value=client.configured_identity())
    client._embed_prepared_batch = AsyncMock()
    monkeypatch.setattr(indexer, "embedder", client)
    return indexer


async def test_never_policy_reaches_the_binding(tmp_notes_dir, offline_collection, monkeypatch):
    await create_note(title="Subject", content="Indexed with the first model.")
    indexer = await swap_model(monkeypatch, "replacement-model")

    with pytest.raises(EmbeddingMigrationError):
        await indexer.ensure_collection()

    indexer.embedder._embed_prepared_batch.assert_not_awaited()
    generations = (await get_embedding_status())["generations"]
    assert [g["model"] for g in generations if g["active"]] == ["offline-model"]


async def test_status_of_a_matching_index(tmp_notes_dir, offline_collection):
    await create_note(title="Subject", content="Indexed.")
    indexer = await get_indexer()

    status = await get_embedding_status()

    assert status["matches_active"] is True
    assert status["active_embedding_profile"] is None
    assert status["embedding_model"] == "offline-model"
    assert status["embedding_dim"] == indexer.embedder.dim
    assert status["embedding_input_encoding"] == "text"
    assert status["embedding_cache_namespace"] == "offline"
    assert status["embedding_auto_migrate"] == settings.embedding_auto_migrate
    assert (
        status["embedding_inline_migration_max_points"]
        == settings.embedding_inline_migration_max_points
    )
    assert status["logical_collection_name"] == indexer.logical_collection_name
    (generation,) = status["generations"]
    assert set(generation) == {
        "collection",
        "active",
        "state",
        "epoch",
        "model",
        "dimension",
        "document_fingerprint",
        "points",
        "copied_sources",
        "total_sources",
        "previous_collection",
        "updated_at",
    }
    assert generation["active"] is True
    assert generation["state"] == "ready"
    assert generation["points"] > 0
    assert generation["document_fingerprint"] == status["document_fingerprint"]


async def test_status_of_a_mismatched_index_changes_nothing(
    tmp_notes_dir, offline_collection, monkeypatch
):
    await create_note(title="Subject", content="Indexed.")
    before = await get_embedding_status()
    indexer = await swap_model(monkeypatch, "replacement-model")
    bind = AsyncMock()
    monkeypatch.setattr(migration_module, "ensure_notes_collection", bind)

    status = await get_embedding_status()

    assert status["matches_active"] is False
    assert status["embedding_model"] == "replacement-model"
    assert status["document_fingerprint"] != before["document_fingerprint"]
    assert status["generations"] == before["generations"]
    bind.assert_not_awaited()
    indexer.embedder.resolve_identity.assert_not_awaited()
    indexer.embedder._embed_prepared_batch.assert_not_awaited()


@pytest.mark.parametrize("dimension_known", [True, False])
async def test_status_of_an_uninitialized_index(
    tmp_notes_dir, offline_collection, monkeypatch, dimension_known
):
    embedder = (await get_indexer()).embedder
    if not dimension_known:
        monkeypatch.setattr(embedder, "dim", 0)

    status = await get_embedding_status()

    assert status["generations"] == []
    assert status["matches_active"] is None
    assert (status["document_fingerprint"] is not None) is dimension_known
    assert (await offline_collection.get_collections()).collections == []
    embedder._embed_prepared_batch.assert_not_awaited()
