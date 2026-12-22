"""Inject lazy resource getters, not eagerly initialized backend clients."""

from collections.abc import Awaitable, Callable
from dataclasses import dataclass

from vector_core.glossary import GlossaryIndexer, GlossaryStore

from mcp_notes import singletons
from mcp_notes.facts import FactIndexer, FactStore, SourceIntegrityManager
from mcp_notes.indexing.indexer import NoteIndexer
from mcp_notes.links.resolver import LinkResolver
from mcp_notes.search.engine import NoteSearchEngine
from mcp_notes.services import NoteService
from mcp_notes.storage.filesystem import NoteStore
from mcp_notes.storage.git import GitManager


@dataclass(frozen=True, kw_only=True)
class Deps:
    get_store: Callable[[], NoteStore] = singletons.get_store
    get_git: Callable[[], GitManager] = singletons.get_git
    get_links: Callable[[], LinkResolver] = singletons.get_links
    get_fact_store: Callable[[], FactStore] = singletons.get_fact_store
    get_glossary_store: Callable[[], GlossaryStore] = singletons.get_glossary_store
    get_integrity_manager: Callable[[], SourceIntegrityManager] = singletons.get_integrity_manager
    get_note_service: Callable[[], Awaitable[NoteService]] = singletons.get_note_service
    get_search: Callable[[], Awaitable[NoteSearchEngine]] = singletons.get_search
    get_indexer: Callable[[], Awaitable[NoteIndexer]] = singletons.get_indexer
    get_fact_indexer: Callable[[], Awaitable[FactIndexer]] = singletons.get_fact_indexer
    get_glossary_indexer: Callable[[], Awaitable[GlossaryIndexer]] = singletons.get_glossary_indexer
    # Bulk writes are durable before the subsequent index refresh, which may fail.
    on_notes_changed: Callable[[], Awaitable[None]] | None = None
    # The MCP mutation guard has its own patchable getter, independent of reindexing.
    mutation_indexer: Callable[[], Awaitable[NoteIndexer]] = singletons.get_indexer


DEFAULT_DEPS = Deps()
