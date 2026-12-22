"""Note linking operations.

Tools:
- get_note_links: Get incoming and outgoing links for a note
"""

from mcp_notes.app import mcp
from mcp_notes.ops import Deps
from mcp_notes.ops import links as _ops
from mcp_notes.singletons import get_links


def _deps() -> Deps:
    # Resolved per call so patches of this module's getters take effect.
    return Deps(
        get_links=get_links,
    )


@mcp.tool()
async def get_note_links(note_id: str) -> dict:
    """
    Get incoming and outgoing links for a note.

    Args:
        note_id: Note UUID string

    Returns:
        NoteLinks with outgoing, incoming (backlinks), and broken links
    """
    return await _ops.get_note_links(note_id=note_id, deps=_deps())
