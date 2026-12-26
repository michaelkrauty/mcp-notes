"""Shared pytest fixtures for mcp-notes tests."""

# Application imports must follow the environment setup.
# ruff: noqa: PLC0415, PLR0915

import asyncio
import atexit
import os
from contextlib import asynccontextmanager
from pathlib import Path
from tempfile import TemporaryDirectory, gettempdir
from types import SimpleNamespace
from unittest.mock import AsyncMock
from uuid import uuid4

import httpx
import pytest

# Pydantic matches environment names case-insensitively. Remove every spelling
# before setting defaults, including credentials and shared collection names.
for key in list(os.environ):
    if key.upper().startswith(("VECTOR_", "NOTES_", "GIT_")) or key.upper() in {
        "HTTP_PROXY",
        "HTTPS_PROXY",
        "ALL_PROXY",
    }:
        del os.environ[key]

# Stdio subprocesses inherit HOME but not necessarily the service settings.
_TEST_DATA = TemporaryDirectory(prefix="mcp-notes-tests-")
TEST_DATA_DIR = Path(_TEST_DATA.name)
atexit.register(_TEST_DATA.cleanup)
_QDRANT_URL = os.environ.get("MCP_NOTES_TEST_QDRANT_URL", "").strip().rstrip("/")
_EMBEDDING_URL = (
    os.environ.get("MCP_NOTES_TEST_EMBEDDING_URL", "").strip().rstrip("/").removesuffix("/v1")
)
_EMBEDDING_MODEL = os.environ.get("MCP_NOTES_TEST_EMBEDDING_MODEL", "").strip()
# An unsupported scheme fails before opening a socket, even on a host with local services.
_OFFLINE = "offline://disabled"
os.environ.update(
    HOME=str(TEST_DATA_DIR),
    XDG_CONFIG_HOME=str(TEST_DATA_DIR / ".config"),
    XDG_CACHE_HOME=str(TEST_DATA_DIR / ".cache"),
    XDG_DATA_HOME=str(TEST_DATA_DIR / ".local/share"),
    GIT_CONFIG_NOSYSTEM="1",
    NOTES_DIR=str(TEST_DATA_DIR / "notes"),
    VECTOR_CACHE_DIR=str(TEST_DATA_DIR / "cache"),
    VECTOR_SHARED_DATA_DIR=str(TEST_DATA_DIR / "shared"),
    VECTOR_EMBEDDING_CONFIG="",
    VECTOR_QDRANT_URL=_QDRANT_URL or _OFFLINE,
    VECTOR_EMBEDDING_MODEL=_EMBEDDING_MODEL,
    VECTOR_EMBEDDING_DOCUMENT_RETRY_TIMEOUT_SECONDS="0",
    VECTOR_EMBEDDING_QUERY_RETRY_TIMEOUT_SECONDS="0",
)


def _probe_embedding_service() -> int | None:
    """Check the selected model and get its width before any settings are cached."""
    if not _EMBEDDING_URL:
        return None
    try:
        response = httpx.post(
            f"{_EMBEDDING_URL}/v1/embeddings",
            json={"model": _EMBEDDING_MODEL, "input": "probe"},
            timeout=10.0,
        )
        if response.status_code != 200:
            return None
        vector = response.json()["data"][0]["embedding"]
        return len(vector) if isinstance(vector, list) and vector else None
    except (httpx.HTTPError, httpx.InvalidURL, ValueError, LookupError, TypeError):
        return None


# Never pair a real endpoint with the fallback width used by offline tests.
EMBEDDING_DIM_FROM_SERVICE = _probe_embedding_service()
os.environ["VECTOR_EMBEDDING_URL"] = _EMBEDDING_URL if EMBEDDING_DIM_FROM_SERVICE else _OFFLINE
os.environ["VECTOR_EMBEDDING_DIM"] = str(EMBEDDING_DIM_FROM_SERVICE or 128)

from vector_core.settings import settings as _vector_settings  # noqa: E402

vars(_vector_settings)  # Read the environment now, before a test changes it.


@pytest.fixture(autouse=True)
def isolated_embedding_settings(monkeypatch):
    """Disable the profile file and drop settings cached under another configuration."""
    from vector_core.settings import clear_service_settings_cache  # noqa: PLC0415

    monkeypatch.setenv("VECTOR_EMBEDDING_CONFIG", "")
    clear_service_settings_cache()
    yield
    clear_service_settings_cache()


def qdrant_and_embeddings_available() -> bool:
    """Only probe Qdrant for a full stack the caller explicitly selected."""
    if not _QDRANT_URL or not EMBEDDING_DIM_FROM_SERVICE:
        return False
    try:
        return httpx.get(f"{_QDRANT_URL}/collections", timeout=2.0).status_code == 200
    except (httpx.HTTPError, httpx.InvalidURL):
        return False


# Tests that index or search for real need both services. Without them the
# work fails at the first embedding call, which says nothing about the code
# under test, so they are skipped rather than failed.
requires_full_stack = pytest.mark.skipif(
    not qdrant_and_embeddings_available(),
    reason="Qdrant and/or embedding service not available",
)


# Logical collection names tests have claimed. Only these can be deleted by
# delete_test_collection; the pending set holds those not yet cleaned up, for
# the end-of-session sweep.
_OWNED_TEST_COLLECTIONS: set[str] = set()
_PENDING_TEST_COLLECTIONS: set[str] = set()


def _claim(logical_name: str) -> str:
    from vector_core.settings import settings as vector_settings  # noqa: PLC0415

    if vector_settings.collection_name and logical_name == vector_settings.collection_name:
        raise RuntimeError(
            f"Refusing to treat the configured collection {logical_name!r} as a test collection"
        )
    _OWNED_TEST_COLLECTIONS.add(logical_name)
    _PENDING_TEST_COLLECTIONS.add(logical_name)
    return logical_name


def claim_notes_test_collection(notes_dir: Path) -> str:
    """Claim the collection named after a temporary notes directory.

    Refuses a directory outside the system temporary directory, and a name
    that is really a configured shared collection, so a test can never adopt
    a collection it did not create.
    """
    from vector_core.storage.qdrant import generate_collection_name  # noqa: PLC0415

    from mcp_notes.settings import settings  # noqa: PLC0415

    path = notes_dir.resolve()
    if path.is_relative_to(TEST_DATA_DIR.resolve()) or not path.is_relative_to(
        Path(gettempdir()).resolve()
    ):
        raise RuntimeError(f"Refusing a test collection for non-temporary {notes_dir}")
    return _claim(generate_collection_name(str(notes_dir), prefix=settings.collection_prefix))


def claim_test_collection(logical_name: str) -> str:
    """Claim a test-only logical collection name (it must start with ``test_``)."""
    if not logical_name.startswith("test_"):
        raise RuntimeError(f"Refusing to claim non-test collection name {logical_name!r}")
    return _claim(logical_name)


async def delete_test_collection(logical_name: str) -> None:
    """Delete everything stored for a claimed test logical collection name.

    A logical name is an alias (``<name>__active``) for the physical
    ``vcgen_*`` collection of its current embedding generation, so deleting a
    collection called ``logical_name`` alone removes nothing. This removes the
    alias, every generation whose manifest names ``logical_name``, and a legacy
    collection that still uses the name directly. Only names a test claimed
    are touched, and a name stays pending for the session sweep until its
    cleanup succeeds. Best-effort: Qdrant may be unavailable.
    """
    if logical_name not in _OWNED_TEST_COLLECTIONS:
        raise RuntimeError(f"Refusing to delete unclaimed collection {logical_name!r}")

    from qdrant_client.models import DeleteAlias, DeleteAliasOperation  # noqa: PLC0415
    from vector_core.storage.qdrant import QdrantStorage  # noqa: PLC0415

    storage = QdrantStorage(url=_QDRANT_URL or _OFFLINE)
    try:
        client = await storage.get_client()
        alias = f"{logical_name}__active"
        if any(found.alias_name == alias for found in (await client.get_aliases()).aliases):
            await client.update_collection_aliases(
                change_aliases_operations=[
                    DeleteAliasOperation(delete_alias=DeleteAlias(alias_name=alias))
                ]
            )
        for collection in (await client.get_collections()).collections:
            name = collection.name
            if name != logical_name:
                if not name.startswith("vcgen_"):
                    continue
                metadata = await storage.get_metadata(name) or {}
                if metadata.get("embedding_generation", {}).get("logical_name") != logical_name:
                    continue
            await client.delete_collection(name)
    except Exception:
        return  # Cleanup failure shouldn't fail the test; the sweep retries it
    finally:
        try:
            await storage.close()
        except Exception:
            pass
    _PENDING_TEST_COLLECTIONS.discard(logical_name)


def delete_test_collection_sync(logical_name: str) -> None:
    """Run ``delete_test_collection`` from synchronous fixture teardown.

    Runs on its own thread and event loop so it neither depends on nor
    disturbs a loop the test may have left behind.
    """
    if not _QDRANT_URL:
        return

    import threading  # noqa: PLC0415

    thread = threading.Thread(
        target=lambda: asyncio.run(delete_test_collection(logical_name)), daemon=True
    )
    thread.start()
    thread.join(timeout=30.0)


@pytest.fixture
def mock_collection_mutation(monkeypatch):
    """Stub the writer boundary explicitly for mocked tool tests only."""
    from mcp_notes.tools import mutation  # noqa: PLC0415

    @asynccontextmanager
    async def collection_operation():
        yield

    indexer = SimpleNamespace(collection_operation=collection_operation)
    getter = AsyncMock(return_value=indexer)
    monkeypatch.setattr(mutation, "get_indexer", getter)
    return getter


@pytest.fixture
def offline_identity_resolved() -> bool:
    """Whether offline_collection's embedders resolve their identity for real.

    By default resolve_identity() is mocked and the client never records a
    resolved identity, so vector-core's lock-free binding check never
    confirms a binding. A test module that overrides this fixture to return
    True gets embedders whose real resolve_identity() probes the mocked
    backend, as a bound server process does.
    """
    return False


@pytest.fixture
async def offline_collection(request, tmp_path, monkeypatch, offline_identity_resolved):
    """Back the tools' notes collection with an in-process stack, by opt-in.

    Binding the notes collection resolves the embedding identity with a real
    embedding request, so any tool that indexes needs Qdrant and an embedding
    service, even in a test whose subject is the filesystem, git, metadata or
    the glossary store. A test that opts in gets singletons whose indexer and
    search engine share one in-memory Qdrant database and use deterministic
    embedders that never reach the network. The configured services are
    ignored either way, so an opted-in test behaves the same with or without
    them. Every other test, every requires_full_stack test included, keeps
    the configured services; a full-stack test cannot opt in.

    Yields the in-memory database, for tests that inspect what was stored.
    """
    from qdrant_client import AsyncQdrantClient  # noqa: PLC0415
    from vector_core import EmbeddingClient, QdrantStorage  # noqa: PLC0415
    from vector_core.settings import settings as vector_settings  # noqa: PLC0415

    import mcp_notes.indexing.indexer as indexer_module  # noqa: PLC0415
    import mcp_notes.search.engine as engine_module  # noqa: PLC0415
    import mcp_notes.singletons as singletons_module  # noqa: PLC0415

    if requires_full_stack.mark in request.node.iter_markers("skipif"):
        raise RuntimeError(f"{request.node.nodeid} requires the full stack; it cannot run offline")

    database = AsyncQdrantClient(location=":memory:")
    dimension = vector_settings.embedding_dim
    handles: list[QdrantStorage | EmbeddingClient] = []

    class SharedDatabaseStorage(QdrantStorage):
        """A handle onto the test's database, like a connection to one server.

        Closing a handle releases it but leaves the database open: the
        indexer and search engine close their handles independently, and the
        fixture owns the database.
        """

        def _new_client(self) -> AsyncQdrantClient:
            return database

        async def close(self) -> None:
            self._client = None
            await super().close()

    def offline_storage() -> QdrantStorage:
        storage = SharedDatabaseStorage(url="http://offline.invalid", embedding_dim=dimension)
        handles.append(storage)
        return storage

    def offline_embedder() -> EmbeddingClient:
        client = EmbeddingClient(
            base_url="http://offline.invalid",
            model="offline-model",
            dim=dimension,
            profile="raw",
            cache_namespace="offline",
            cache_path=tmp_path / "offline-embeddings.db",
        )
        if not offline_identity_resolved:
            client.resolve_identity = AsyncMock(return_value=client.configured_identity())
        client._embed_prepared_batch = AsyncMock(
            side_effect=lambda texts: [[1.0] + [0.0] * (dimension - 1) for _ in texts]
        )
        handles.append(client)
        return client

    def offline(component):
        def create(note_store, storage=None, embedder=None, **options):
            return component(
                note_store=note_store,
                storage=storage or offline_storage(),
                embedder=embedder or offline_embedder(),
                **options,
            )

        return create

    # The getters build the indexer and search engine, and the glossary and
    # fact indexers borrow the indexer's storage and embedder, so patching
    # these two constructors covers every vector client the tools reach, and
    # keeps covering them when a test resets or cleans up the singletons.
    monkeypatch.setattr(indexer_module, "NoteIndexer", offline(indexer_module.NoteIndexer))
    monkeypatch.setattr(engine_module, "NoteSearchEngine", offline(engine_module.NoteSearchEngine))
    async_singletons = (
        singletons_module._indexer,
        singletons_module._search_engine,
        singletons_module._glossary_indexer,
        singletons_module._fact_indexer,
        singletons_module._note_service,
    )
    for singleton in async_singletons:
        singleton.reset()

    yield database

    # Later tests must not inherit instances bound to a closed database.
    for singleton in async_singletons:
        singleton.reset()
    for handle in handles:
        await handle.close()
    await database.close()


@pytest.fixture
def tmp_notes_dir(tmp_path, monkeypatch, request):
    """Create temporary notes directory and configure settings."""
    notes_dir = tmp_path / f"notes_{uuid4().hex[:12]}"
    notes_dir.mkdir()

    # Patch settings to use temp directory
    monkeypatch.setenv("NOTES_DIR", str(notes_dir))

    # Reset GlobalVocabulary singleton from vector-core (must be done BEFORE mcp-notes singletons)
    from vector_core.embeddings.global_vocab import GlobalVocabulary

    from mcp_notes.indexing.indexer import notes_codebase_id

    GlobalVocabulary.reset_instance()

    # Reset global instances in singletons module
    import mcp_notes.singletons as singletons_module

    # Save sync singleton instances (get current instance if any)
    original_store = singletons_module._note_store.get_if_initialized()
    original_git = singletons_module._git_manager.get_if_initialized()
    original_links = singletons_module._link_resolver.get_if_initialized()
    original_glossary_store = singletons_module._glossary_store.get_if_initialized()
    original_fact_store = singletons_module._fact_store.get_if_initialized()
    original_integrity = singletons_module._integrity_manager.get_if_initialized()

    # Also reset settings
    from mcp_notes.settings import settings

    original_notes_dir = settings.dir
    settings.dir = notes_dir

    # Create temp glossary database (to isolate from shared DB)
    from vector_core.glossary import GlossaryStore

    glossary_db_path = tmp_path / "glossary.db"
    temp_glossary_store = GlossaryStore(db_path=glossary_db_path)

    # Create temp fact database (to isolate from shared DB)
    from vector_core.facts import FactStore

    fact_db_path = tmp_path / "facts.db"
    temp_fact_store = FactStore(db_path=fact_db_path)

    # Reset sync singletons and inject temp instances
    singletons_module._note_store.reset()
    singletons_module._git_manager.reset()
    singletons_module._link_resolver.reset()
    singletons_module._glossary_store.set_instance(temp_glossary_store)
    singletons_module._fact_store.set_instance(temp_fact_store)
    singletons_module._integrity_manager.reset()

    # Reset async singletons using AsyncSingleton.reset()
    singletons_module._indexer.reset()
    singletons_module._search_engine.reset()
    singletons_module._glossary_indexer.reset()
    singletons_module._fact_indexer.reset()
    singletons_module._note_service.reset()  # CRITICAL: Must reset to use new store

    # An in-memory collection has no counterpart to clean up on the server.
    collection_name = None
    if _QDRANT_URL and "offline_collection" not in request.fixturenames:
        collection_name = claim_notes_test_collection(notes_dir)

    yield notes_dir

    # Cleanup: delete the test collection, its alias and generations from Qdrant
    if collection_name is not None:
        delete_test_collection_sync(collection_name)

    # Restore sync singleton state using set_instance
    singletons_module._note_store.set_instance(original_store)
    singletons_module._git_manager.set_instance(original_git)
    singletons_module._link_resolver.set_instance(original_links)
    singletons_module._glossary_store.set_instance(original_glossary_store)
    singletons_module._fact_store.set_instance(original_fact_store)
    singletons_module._integrity_manager.set_instance(original_integrity)

    # Reset async singletons (they will reinitialize on next use)
    singletons_module._indexer.reset()
    singletons_module._search_engine.reset()
    singletons_module._glossary_indexer.reset()
    singletons_module._fact_indexer.reset()
    singletons_module._note_service.reset()

    GlobalVocabulary.get_instance().unregister_codebase(notes_codebase_id(notes_dir))
    GlobalVocabulary.reset_instance()

    settings.dir = original_notes_dir


@pytest.fixture
def sample_note_content():
    """Sample note content for testing."""
    return """# Test Note

This is a sample note for testing.

## Section 1

Some content in section 1.

## Section 2

More content here with [[wikilinks]] and #tags.
"""


@pytest.fixture
def sample_frontmatter_note():
    """Sample note with frontmatter."""
    return """---
title: Test Note with Frontmatter
tags:
  - python
  - testing
category: work/projects
---

# Main Content

This note has YAML frontmatter.
"""


def pytest_sessionfinish(session, exitstatus):
    """Retry only this session's claims. Other pytest paths are not ours."""

    async def cleanup():
        # Collections whose teardown did not run or did not succeed
        for logical_name in sorted(_PENDING_TEST_COLLECTIONS):
            await delete_test_collection(logical_name)

    try:
        if _QDRANT_URL and _PENDING_TEST_COLLECTIONS:
            asyncio.run(cleanup())
    finally:
        _TEST_DATA.cleanup()
