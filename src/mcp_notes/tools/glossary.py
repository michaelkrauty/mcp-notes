"""Glossary management operations.

Tools:
- add_glossary_entry: Add a new glossary entry
- lookup_term: Exact lookup by term or alias
- search_glossary: Semantic search for glossary entries
- list_glossary: List all glossary entries
- update_glossary_entry: Update an existing entry
- delete_glossary_entry: Delete an entry
"""

import warnings

from pydantic.json_schema import PydanticJsonSchemaWarning
from vector_core import UNSET, UnsetType

from mcp_notes.app import mcp
from mcp_notes.ops import Deps
from mcp_notes.ops import glossary as _ops
from mcp_notes.singletons import (
    get_glossary_indexer,
    get_glossary_store,
    get_integrity_manager,
    get_search,
)
from mcp_notes.tools import mutation

# Suppress warning for UNSET sentinel (intentionally non-JSON-serializable)
warnings.filterwarnings(
    "ignore",
    category=PydanticJsonSchemaWarning,
    message=".*UNSET.*",
)


def _deps() -> Deps:
    # Resolved per call so patches of this module's getters take effect.
    return Deps(
        get_glossary_store=get_glossary_store,
        get_integrity_manager=get_integrity_manager,
        get_search=get_search,
        get_glossary_indexer=get_glossary_indexer,
        mutation_indexer=mutation.get_indexer,
    )


@mcp.tool()
async def add_glossary_entry(
    term: str,
    expansion: str,
    definition: str,
    domain: str | None = None,
    aliases: list[str] | None = None,
) -> dict:
    """
    Add a new glossary entry.

    Args:
        term: Canonical term (e.g., "USAF")
        expansion: Full expansion (e.g., "United States Air Force")
        definition: Detailed definition
        domain: Optional category (e.g., "military", "tech", "finance")
        aliases: Optional alternative terms that point to this entry

    Returns:
        Created entry as dict, or error dict for blank/duplicate input
    """
    return await _ops.add_glossary_entry(
        term=term,
        expansion=expansion,
        definition=definition,
        domain=domain,
        aliases=aliases,
        deps=_deps(),
    )


@mcp.tool()
async def lookup_term(term: str) -> dict:
    """
    Exact lookup by term or alias (case-insensitive).

    Args:
        term: Term to look up (e.g., "usaf", "USAF", "US Air Force")

    Returns:
        Glossary entry if found, or error dict
    """
    return await _ops.lookup_term(term=term, deps=_deps())


@mcp.tool()
async def search_glossary(
    query: str,
    domain: str | None = None,
    limit: int = 10,
) -> list[dict] | dict:
    """
    Semantic search for glossary entries.

    Args:
        query: Natural language search query
        domain: Optional domain filter
        limit: Max results (default 10, max 100)

    Returns:
        List of matching entries with relevance scores, or error dict
    """
    return await _ops.search_glossary(query=query, domain=domain, limit=limit, deps=_deps())


@mcp.tool()
async def list_glossary(
    domain: str | None = None,
    limit: int = 50,
) -> list[dict]:
    """
    List all glossary entries with optional domain filter.

    Args:
        domain: Optional domain filter
        limit: Max results (default 50, max 100)

    Returns:
        List of glossary entry summaries
    """
    return await _ops.list_glossary(domain=domain, limit=limit, deps=_deps())


@mcp.tool()
async def update_glossary_entry(
    term_or_id: str,
    term: str | None = None,
    expansion: str | None = None,
    definition: str | None = None,
    domain: str | None | UnsetType = UNSET,
    aliases: list[str] | None | UnsetType = UNSET,
) -> dict:
    """
    Update an existing glossary entry. Only provided fields are updated.

    Args:
        term_or_id: Term (case-insensitive) or UUID to identify the entry
        term: New canonical term (optional)
        expansion: New expansion (optional)
        definition: New definition (optional)
        domain: New domain (optional, pass "" or null to clear)
        aliases: New aliases (optional, pass [] to clear)

    Returns:
        Updated entry as dict
    """
    return await _ops.update_glossary_entry(
        term_or_id=term_or_id,
        term=term,
        expansion=expansion,
        definition=definition,
        domain=domain,
        aliases=aliases,
        deps=_deps(),
    )


@mcp.tool()
async def delete_glossary_entry(term_or_id: str) -> dict:
    """
    Delete a glossary entry by term or UUID.

    Args:
        term_or_id: Term (case-insensitive) or UUID string

    Returns:
        Success status or error
    """
    return await _ops.delete_glossary_entry(term_or_id=term_or_id, deps=_deps())
