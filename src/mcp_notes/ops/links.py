"""Note linking operations.

Operations:
- get_note_links: Get incoming and outgoing links for a note
"""

from uuid import UUID

from mcp_notes.ops._deps import DEFAULT_DEPS, Deps


async def get_note_links(note_id: UUID, *, deps: Deps = DEFAULT_DEPS) -> dict:
    """Get incoming and outgoing links for a note."""
    return deps.get_links().get_note_links(note_id).model_dump(mode="json")
