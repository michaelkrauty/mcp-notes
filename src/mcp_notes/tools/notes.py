"""Core note CRUD operations.

Tools:
- create_note: Create a new note with auto-generated UUID
- read_note: Read a note by its UUID
- update_note: Update an existing note
- delete_note: Delete a note
"""

from mcp.server.mcpserver import Context
from vector_core.errors import is_error_response

from mcp_notes.app import mcp, notify_note_resources
from mcp_notes.ops import Deps
from mcp_notes.ops import notes as _ops
from mcp_notes.singletons import get_note_service
from mcp_notes.tools import mutation


def _deps() -> Deps:
    # Resolved per call so patches of this module's getters take effect.
    return Deps(
        get_note_service=get_note_service,
        mutation_indexer=mutation.get_indexer,
    )


@mcp.tool()
async def create_note(
    title: str,
    content: str,
    tags: list[str] | None = None,
    category: str | None = None,
    context: Context | None = None,
) -> dict:
    """
    Create a new note with auto-generated UUID.

    Args:
        title: Note title
        content: Note body content (markdown)
        tags: Optional list of tags (lowercase, hyphenated)
        category: Optional category path (e.g., "work/projects")

    Returns:
        Created note as dict
    """
    result = await _ops.create_note(
        title=title, content=content, tags=tags, category=category, deps=_deps()
    )
    if not is_error_response(result):
        await notify_note_resources(context)
    return result


@mcp.tool()
async def read_note(note_id: str) -> dict:
    """
    Read a note by its UUID.

    Args:
        note_id: Note UUID string

    Returns:
        Note as dict
    """
    return await _ops.read_note(note_id=note_id, deps=_deps())


@mcp.tool()
async def update_note(
    note_id: str,
    title: str | None = None,
    content: str | None = None,
    tags: list[str] | None = None,
    category: str | None = None,
    context: Context | None = None,
) -> dict:
    """
    Update an existing note. Only provided fields are updated.

    Args:
        note_id: Note UUID string
        title: New title (optional, may cause file rename)
        content: New body content (optional)
        tags: New tags (optional, pass empty list to clear)
        category: New category (optional, may cause file move, pass empty string to clear)

    Returns:
        Updated note as dict
    """
    result = await _ops.update_note(
        note_id=note_id, title=title, content=content, tags=tags, category=category, deps=_deps()
    )
    if not is_error_response(result):
        await notify_note_resources(context)
    return result


@mcp.tool()
async def delete_note(note_id: str, context: Context | None = None) -> dict:
    """
    Delete a note. The note is removed from the filesystem and search index,
    but remains recoverable from git history.

    Args:
        note_id: Note UUID string

    Returns:
        Success status
    """
    result = await _ops.delete_note(note_id=note_id, deps=_deps())
    if not is_error_response(result):
        await notify_note_resources(context)
    return result
