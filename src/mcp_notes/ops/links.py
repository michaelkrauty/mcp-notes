"""Note linking operations.

Operations:
- get_note_links: Get incoming and outgoing links for a note
"""

from uuid import UUID

from vector_core.errors import ErrorCode, error_response

from mcp_notes.ops._deps import DEFAULT_DEPS, Deps


async def get_note_links(note_id: str, *, deps: Deps = DEFAULT_DEPS) -> dict:
    """Get incoming and outgoing links for a note."""
    links = deps.get_links()

    try:
        uuid = UUID(note_id)
    except ValueError:
        return error_response(ErrorCode.INVALID_UUID, f"Invalid UUID: {note_id}")

    note_links = links.get_note_links(uuid)
    return note_links.model_dump(mode="json")
