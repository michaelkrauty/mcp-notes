"""Health and maintenance operations for notes.

Tools:
- reindex_notes: Force reindex all notes
- check_note_health: Check health of all notes
- get_embedding_status: Inspect the embedding configuration and index generations
"""

from mcp_notes.app import mcp
from mcp_notes.ops import Deps
from mcp_notes.ops import health as _ops
from mcp_notes.singletons import get_indexer, get_links, get_store


def _deps() -> Deps:
    # Resolved per call so patches of this module's getters take effect.
    return Deps(
        get_store=get_store,
        get_links=get_links,
        get_indexer=get_indexer,
    )


@mcp.tool()
async def reindex_notes() -> dict:
    """
    Force reindex all notes (useful after manual file edits).

    Returns:
        Index status
    """
    return await _ops.reindex_notes(deps=_deps())


@mcp.tool()
async def check_note_health() -> dict:
    """
    Check health of all notes, reporting parse errors and issues.

    Returns:
        Health report with total notes, parse errors, and recommendations
    """
    return await _ops.check_note_health(deps=_deps())


@mcp.tool()
async def get_embedding_status() -> dict:
    """
    Report the embedding configuration and index generations without changing them.

    Never contacts the embedding backend or starts a migration. matches_active
    is null when there is no active generation or the dimension is not yet known.

    Returns:
        Embedding settings, document fingerprint, generations, and whether the
        configured embedding space matches the active generation
    """
    return await _ops.get_embedding_status(deps=_deps())
