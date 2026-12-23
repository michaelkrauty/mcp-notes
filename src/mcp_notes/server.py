"""MCP Notes Server - Semantic note management with vector search."""

# Names imported here are re-exported. Importing tools registers them with mcp.
# ruff: noqa: F401

from mcp_notes import tools
from mcp_notes.app import mcp
from mcp_notes.singletons import (
    cleanup_async_resources,
    get_fact_indexer,
    get_fact_store,
    get_git,
    get_glossary_indexer,
    get_glossary_store,
    get_indexer,
    get_integrity_manager,
    get_links,
    get_note_service,
    get_search,
    get_store,
)
from mcp_notes.tools.facts import manage_facts, query_facts
from mcp_notes.tools.glossary import manage_glossary, query_glossary
from mcp_notes.tools.health import get_status, index_notes
from mcp_notes.tools.notes import create_note, delete_note, read_note, update_note
from mcp_notes.tools.organize import organize_notes
from mcp_notes.tools.search import list_notes, search_notes


def main() -> None:
    """Run the existing stdio entry point without an import cycle."""
    from mcp_notes.__main__ import main as run  # noqa: PLC0415

    run()
