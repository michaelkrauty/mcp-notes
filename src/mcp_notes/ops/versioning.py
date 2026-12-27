"""Version history operations for notes.

Operations:
- get_note_history: Get version history from git
- restore_note_version: Restore a note to a previous version
"""

import logging
from uuid import UUID

from vector_core import validate_limit
from vector_core.errors import ErrorCode, error_response

from mcp_notes.ops._deps import DEFAULT_DEPS, Deps
from mcp_notes.ops._mutation import collection_mutation, prepare_collection_mutation
from mcp_notes.settings import settings
from mcp_notes.storage.filesystem import NoteNotFoundError

logger = logging.getLogger(__name__)


async def get_note_history(
    note_id: UUID, limit: int = 10, *, deps: Deps = DEFAULT_DEPS
) -> list[dict]:
    """Get version history for a note from git."""
    # Get current path for history tracking
    note_path = deps.get_store().get_note_path(note_id)
    versions = deps.get_git().get_history(
        note_id, limit=validate_limit(limit, default=10), path=note_path
    )
    return [v.model_dump(mode="json") for v in versions]


@collection_mutation
async def restore_note_version(
    note_id: str,
    version_id: str,
    *,
    deps: Deps = DEFAULT_DEPS,
) -> dict:
    """Restore a note to a previous version (creates new commit)."""
    try:
        uuid = UUID(note_id)
    except ValueError:
        return error_response(ErrorCode.INVALID_UUID, f"Invalid UUID: {note_id}")

    store = deps.get_store()
    git = deps.get_git()
    indexer = await deps.get_indexer()

    await prepare_collection_mutation(deps.mutation_indexer)
    # Get title and current path
    try:
        note = store.read(uuid)
        title = note.title
        current_path = store.get_note_path(uuid)
    except NoteNotFoundError:
        title = "Unknown"
        current_path = None

    # Restore via git with current path
    commit_sha = git.restore_version(uuid, version_id, title, current_path=current_path)
    if not commit_sha:
        if git.is_note_deleted_at(uuid, version_id):
            return error_response(
                ErrorCode.INVALID_INPUT,
                f"Version {version_id} is the commit that deleted this note, so it "
                "has no content to restore. Restore an earlier version instead.",
            )
        return error_response(ErrorCode.INTERNAL_ERROR, f"Failed to restore version {version_id}")

    # If the store didn't know the note (deleted-note restore), rebuild the
    # UUID index so the restored file is discoverable again.
    if current_path is None:
        store.uuid_index.rebuild()

    # Re-index
    try:
        await indexer.index_note(uuid, retry_timeout=settings.interactive_retry_timeout)
    except Exception as e:
        logger.warning(f"Failed to index restored note: {e}")

    # Facts were taken from another version, or their source was deleted
    try:
        deps.get_integrity_manager().mark_note_modified(uuid)
    except Exception as e:
        logger.warning(f"Failed to mark fact sources as modified: {e}")

    # Return restored note
    try:
        note = store.read(uuid)
        return note.model_dump(mode="json")
    except NoteNotFoundError:
        return error_response(ErrorCode.NOTE_NOT_FOUND, "Restored note not found")
