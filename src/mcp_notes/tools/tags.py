"""Tag management operations for notes.

Tools:
- list_tags: List all tags with note counts
- rename_tag: Rename a tag across all notes
- merge_tags: Merge multiple tags into one
"""

from mcp.server.mcpserver import Context

from mcp_notes.app import mcp, notify_note_resources
from mcp_notes.ops import Deps
from mcp_notes.ops import tags as _ops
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
async def list_tags() -> list[dict]:
    """
    List all tags with note counts.

    Returns:
        List of tag info
    """
    return await _ops.list_tags(deps=_deps())


@mcp.tool()
async def rename_tag(
    old_tag: str,
    new_tag: str,
    context: Context | None = None,
) -> dict:
    """
    Rename a tag across all notes.

    Args:
        old_tag: Tag to rename
        new_tag: New tag name

    Returns:
        Count of notes updated, or error dict if validation fails
    """
    return await _ops.rename_tag(old_tag=old_tag, new_tag=new_tag, deps=_deps(context))


@mcp.tool()
async def merge_tags(
    source_tags: list[str],
    target_tag: str,
    context: Context | None = None,
) -> dict:
    """
    Merge multiple tags into one.

    Args:
        source_tags: Tags to merge from
        target_tag: Tag to merge into

    Returns:
        Count of notes updated, or error dict if validation fails
    """
    return await _ops.merge_tags(
        source_tags=source_tags, target_tag=target_tag, deps=_deps(context)
    )
