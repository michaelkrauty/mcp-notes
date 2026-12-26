"""Singleton instances and getters for mcp-notes.

Provides thread-safe lazy initialization for all shared resources. Each getter
imports what it builds, so a command that needs no vector backend loads none.
"""

# ruff: noqa: PLC0415

from __future__ import annotations

import atexit
from contextlib import ExitStack
from typing import TYPE_CHECKING, Any

from vector_core import AsyncSingleton, SyncSingleton, sync_cleanup_wrapper

if TYPE_CHECKING:
    from vector_core.glossary import GlossaryIndexer, GlossaryStore

    from mcp_notes.facts import FactIndexer, FactStore, SourceIntegrityManager
    from mcp_notes.indexing.indexer import NoteIndexer
    from mcp_notes.links.resolver import LinkResolver
    from mcp_notes.search.engine import NoteSearchEngine
    from mcp_notes.services.note_service import NoteService
    from mcp_notes.storage.filesystem import NoteStore
    from mcp_notes.storage.git import GitManager

# ============= Sync Singletons =============
# Provides thread-safe initialization with reentrant lock

_note_store: SyncSingleton[NoteStore] = SyncSingleton("note_store")
_git_manager: SyncSingleton[GitManager] = SyncSingleton("git_manager")
_link_resolver: SyncSingleton[LinkResolver] = SyncSingleton("link_resolver")
_glossary_store: SyncSingleton[GlossaryStore] = SyncSingleton("glossary_store")
_fact_store: SyncSingleton[FactStore] = SyncSingleton("fact_store")
_integrity_manager: SyncSingleton[SourceIntegrityManager] = SyncSingleton("integrity_manager")


# ============= Async Singletons =============
# Provides async-safe initialization with proper cleanup handling

_indexer: AsyncSingleton[NoteIndexer] = AsyncSingleton("indexer")
_search_engine: AsyncSingleton[NoteSearchEngine] = AsyncSingleton("search_engine")
_glossary_indexer: AsyncSingleton[GlossaryIndexer] = AsyncSingleton("glossary_indexer")
_fact_indexer: AsyncSingleton[FactIndexer] = AsyncSingleton("fact_indexer")
_note_service: AsyncSingleton[NoteService] = AsyncSingleton("note_service")


# ============= Sync Getters =============


def get_store() -> NoteStore:
    """Get or create NoteStore instance (thread-safe via SyncSingleton)."""
    from mcp_notes.storage.filesystem import NoteStore

    def _create_store() -> NoteStore:
        store = NoteStore()
        store.ensure_directories()
        return store

    return _note_store.get(_create_store)


def get_git() -> GitManager:
    """Get or create GitManager instance (thread-safe via SyncSingleton)."""
    from mcp_notes.storage.git import GitManager

    return _git_manager.get(GitManager)


def get_links() -> LinkResolver:
    """Get or create LinkResolver instance (thread-safe via SyncSingleton)."""
    from mcp_notes.links.resolver import LinkResolver

    return _link_resolver.get(lambda: LinkResolver(note_store=get_store()))


def get_glossary_store() -> GlossaryStore:
    """Get or create GlossaryStore instance (thread-safe via SyncSingleton)."""
    from vector_core.glossary import GlossaryStore

    return _glossary_store.get(GlossaryStore)


def get_fact_store() -> FactStore:
    """Get or create FactStore instance (thread-safe via SyncSingleton)."""
    from mcp_notes.facts import FactStore

    return _fact_store.get(FactStore)


def get_integrity_manager() -> SourceIntegrityManager:
    """Get or create SourceIntegrityManager instance (thread-safe via SyncSingleton)."""
    from mcp_notes.facts import SourceIntegrityManager

    return _integrity_manager.get(lambda: SourceIntegrityManager(fact_store=get_fact_store()))


# ============= Async Getters =============


async def get_indexer() -> NoteIndexer:
    """Get or create NoteIndexer instance (async-safe via AsyncSingleton)."""

    async def _create_indexer() -> NoteIndexer:
        from mcp_notes.indexing.indexer import NoteIndexer

        indexer = NoteIndexer(note_store=get_store(), get_integrity=get_integrity_manager)
        await indexer._ensure_global_vocab()
        return indexer

    return await _indexer.get(_create_indexer)


async def get_search() -> NoteSearchEngine:
    """Get or create NoteSearchEngine instance (async-safe via AsyncSingleton)."""

    async def _create_search_engine() -> NoteSearchEngine:
        from mcp_notes.search.engine import NoteSearchEngine

        engine = NoteSearchEngine(note_store=get_store())
        await engine._ensure_global_vocab()
        return engine

    return await _search_engine.get(_create_search_engine)


async def get_glossary_indexer() -> GlossaryIndexer:
    """Get or create GlossaryIndexer instance (async-safe via AsyncSingleton)."""

    async def _create_glossary_indexer() -> GlossaryIndexer:
        from vector_core.glossary import GlossaryIndexer

        # Get indexer for shared resources
        indexer = await get_indexer()
        return GlossaryIndexer(
            glossary_store=get_glossary_store(),
            collection_name=indexer.logical_collection_name,
            storage=indexer.storage,
            embedder=indexer.embedder,
            global_vocab=indexer.global_vocab,
        )

    return await _glossary_indexer.get(_create_glossary_indexer)


async def get_fact_indexer() -> FactIndexer:
    """Get or create FactIndexer instance (async-safe via AsyncSingleton)."""

    async def _create_fact_indexer() -> FactIndexer:
        from mcp_notes.facts import FactIndexer

        # Get indexer for shared resources
        indexer = await get_indexer()
        return FactIndexer(
            fact_store=get_fact_store(),
            storage=indexer.storage,
            embedder=indexer.embedder,
            global_vocab=indexer.global_vocab,
            collection_name=indexer.logical_collection_name,
        )

    return await _fact_indexer.get(_create_fact_indexer)


async def get_note_service() -> NoteService:
    """Get or create NoteService instance (async-safe via AsyncSingleton)."""

    async def _create_note_service() -> NoteService:
        from mcp_notes.services.note_service import NoteService

        return NoteService(
            store=get_store(),
            git=get_git(),
            indexer=await get_indexer(),
            integrity=get_integrity_manager(),
        )

    return await _note_service.get(_create_note_service)


# ============= Cleanup =============


async def cleanup_async_resources() -> None:
    """Cleanup async resources on shutdown using AsyncSingleton's cleanup."""
    # Release dependents before the shared indexer and its clients.
    await _note_service.close()
    await _fact_indexer.close(lambda f: f.close() if hasattr(f, "close") else None)
    await _glossary_indexer.close(lambda g: g.close() if hasattr(g, "close") else None)
    await _search_engine.close(lambda s: s.close() if hasattr(s, "close") else None)
    await _indexer.close(lambda i: i.close() if hasattr(i, "close") else None)

    # close() returns early when initialization failed before producing an
    # instance, so reset explicitly to clear cached errors and loop-bound locks.
    for singleton in (
        _note_service,
        _fact_indexer,
        _glossary_indexer,
        _search_engine,
        _indexer,
    ):
        singleton.reset()


def _sync_cleanup() -> None:
    """Sync wrapper for cleanup, called on exit."""
    singletons: list[AsyncSingleton[Any]] = [
        _note_service,
        _indexer,
        _search_engine,
        _glossary_indexer,
        _fact_indexer,
    ]
    if not any(s.is_initialized for s in singletons):
        return
    sync_cleanup_wrapper(cleanup_async_resources, singletons)


# Register cleanup handler
atexit.register(_sync_cleanup)


def cleanup_sync_resources() -> None:
    """Release CLI-owned stores without initializing any unused singletons."""
    # Unwind in dependency order. Every close and reset runs even if one raises.
    with ExitStack() as stack:
        for singleton in (_git_manager, _glossary_store, _fact_store):
            stack.callback(singleton.reset)
            store = singleton.get_if_initialized()
            if store is not None:
                stack.callback(store.close)
        stack.callback(_note_store.reset)
        stack.callback(_link_resolver.reset)
        stack.callback(_integrity_manager.reset)
