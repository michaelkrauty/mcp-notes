"""Category management operations for notes.

Tools:
- list_categories: List all categories with note counts and hierarchy
- move_category: Move/rename a category
"""

from mcp.server.mcpserver import Context

from mcp_notes.app import mcp, notify_note_resources
from mcp_notes.ops import Deps
from mcp_notes.ops import categories as _ops
from mcp_notes.singletons import get_git, get_indexer, get_store
from mcp_notes.tools import mutation


def _deps(context: Context | None = None) -> Deps:
    # Resolved per call so patches of this module's getters take effect.
    return Deps(
        get_store=get_store,
        get_git=get_git,
        get_indexer=get_indexer,
        mutation_indexer=mutation.get_indexer,
        on_notes_changed=lambda: notify_note_resources(context),
    )


@mcp.tool()
async def list_categories() -> dict:
    """
    List all categories with note counts and hierarchy.

    Returns:
        Category tree
    """
    return await _ops.list_categories(deps=_deps())


@mcp.tool()
async def move_category(
    old_path: str,
    new_path: str,
    context: Context | None = None,
) -> dict:
    """
    Move/rename a category.

    Args:
        old_path: Current category path
        new_path: New category path

    Returns:
        Count of notes updated
    """
    return await _ops.move_category(old_path=old_path, new_path=new_path, deps=_deps(context))
