"""Version history operations for notes.

Tools:
- get_note_history: Get version history from git
- restore_note_version: Restore a note to a previous version
"""

from mcp.server.mcpserver import Context
from vector_core.errors import is_error_response

from mcp_notes.app import mcp, notify_note_resources
from mcp_notes.ops import Deps
from mcp_notes.ops import versioning as _ops
from mcp_notes.singletons import get_git, get_indexer, get_store
from mcp_notes.tools import mutation


def _deps() -> Deps:
    # Resolved per call so patches of this module's getters take effect.
    return Deps(
        get_store=get_store,
        get_git=get_git,
        get_indexer=get_indexer,
        mutation_indexer=mutation.get_indexer,
    )


@mcp.tool()
async def get_note_history(note_id: str, limit: int = 10) -> list[dict]:
    """
    Get version history for a note from git.

    Uses --follow to track history across file moves/renames.

    Args:
        note_id: Note UUID string
        limit: Max versions to return (default 10, max 100)

    Returns:
        List of version info
    """
    return await _ops.get_note_history(note_id=note_id, limit=limit, deps=_deps())


@mcp.tool()
async def restore_note_version(
    note_id: str,
    version_id: str,
    context: Context | None = None,
) -> dict:
    """
    Restore a note to a previous version (creates new commit).

    Args:
        note_id: Note UUID string
        version_id: Git commit SHA to restore from

    Returns:
        Restored note
    """
    result = await _ops.restore_note_version(note_id=note_id, version_id=version_id, deps=_deps())
    if not is_error_response(result):
        await notify_note_resources(context)
    return result
