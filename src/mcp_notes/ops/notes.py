"""Core note CRUD operations.

Operations:
- create_note: Create a new note with auto-generated UUID
- read_note: Read a note by its UUID
- update_note: Update an existing note
- delete_note: Delete a note
"""

from uuid import UUID

from vector_core.errors import ErrorCode, error_response, is_error_response

from mcp_notes.ops._deps import DEFAULT_DEPS, Deps
from mcp_notes.ops._mutation import collection_mutation, prepare_collection_mutation
from mcp_notes.ops.links import get_note_links
from mcp_notes.ops.versioning import get_note_history


@collection_mutation
async def create_note(
    title: str,
    content: str,
    tags: list[str] | None = None,
    category: str | None = None,
    *,
    deps: Deps = DEFAULT_DEPS,
) -> dict:
    """Create a new note with auto-generated UUID."""
    service = await deps.get_note_service()
    await prepare_collection_mutation(deps.mutation_indexer)
    result = await service.create(title=title, content=content, tags=tags, category=category)
    return result.to_dict()


async def read_note(
    note_id: str,
    include_links: bool = False,
    include_history: bool = False,
    history_limit: int = 10,
    *,
    deps: Deps = DEFAULT_DEPS,
) -> dict:
    """Read a note, optionally wrapped with its links and git history."""
    try:
        uuid = UUID(note_id)
    except ValueError:
        return error_response(ErrorCode.INVALID_UUID, f"Invalid UUID: {note_id}")

    service = await deps.get_note_service()
    note = (await service.read(uuid)).to_dict()
    if not (include_links or include_history):
        return note

    history: list[dict] = []
    if include_history:
        history = await get_note_history(note_id, limit=history_limit, deps=deps)
    missing = is_error_response(note)
    # A deleted note is only recoverable if its versions remain discoverable.
    if missing and not (history and note["error_code"] == ErrorCode.NOTE_NOT_FOUND.value):
        return note

    result: dict = {"note": None if missing else note}
    if include_links:
        result["links"] = await get_note_links(note_id, deps=deps)
    if include_history:
        result["history"] = history
    return result


@collection_mutation
async def update_note(
    note_id: str,
    title: str | None = None,
    content: str | None = None,
    tags: list[str] | None = None,
    category: str | None = None,
    *,
    deps: Deps = DEFAULT_DEPS,
) -> dict:
    """Update an existing note. Only provided fields are updated."""
    try:
        uuid = UUID(note_id)
    except ValueError:
        return error_response(ErrorCode.INVALID_UUID, f"Invalid UUID: {note_id}")

    service = await deps.get_note_service()
    await prepare_collection_mutation(deps.mutation_indexer)
    result = await service.update(
        note_id=uuid,
        title=title,
        content=content,
        tags=tags,
        category=category,
    )
    return result.to_dict()


@collection_mutation
async def delete_note(note_id: str, *, deps: Deps = DEFAULT_DEPS) -> dict:
    """Delete a note; it stays recoverable from git history."""
    try:
        uuid = UUID(note_id)
    except ValueError:
        return error_response(ErrorCode.INVALID_UUID, f"Invalid UUID: {note_id}")

    service = await deps.get_note_service()
    await prepare_collection_mutation(deps.mutation_indexer)
    result = await service.delete(uuid)

    if result.success:
        return {"success": True, "deleted_id": note_id}
    return result.to_dict()
