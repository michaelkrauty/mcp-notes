"""Core note CRUD operations.

Operations:
- create_note: Create a new note with auto-generated UUID
- read_note: Read a note by its UUID
- read_notes: Read notes by UUID or file path
- update_note: Update an existing note
- delete_note: Delete a note
- delete_notes: Delete notes by UUID or file path
- resolve_note: Get the UUID of a note from its file path
"""

import logging
import os
from collections.abc import Callable
from pathlib import Path
from uuid import UUID

from vector_core.cli_utils import make_list_envelope
from vector_core.errors import ErrorCode, error_response, is_error_response

from mcp_notes.models import NoteSummary
from mcp_notes.ops._deps import DEFAULT_DEPS, Deps
from mcp_notes.ops._mutation import collection_mutation, prepare_collection_mutation
from mcp_notes.ops.links import get_note_links
from mcp_notes.ops.versioning import get_note_history
from mcp_notes.services.note_service import save_update
from mcp_notes.settings import settings
from mcp_notes.storage.fileops import NoteTooLargeError
from mcp_notes.storage.filesystem import NoteNotFoundError, NoteStore
from mcp_notes.storage.parser import read_parsed_note

logger = logging.getLogger(__name__)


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
    if not title.strip():
        return error_response(ErrorCode.INVALID_INPUT, "title cannot be empty")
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

    note = None
    try:
        note = deps.get_store().read(uuid).model_dump(mode="json")
    except NoteNotFoundError:
        pass
    history = []
    if include_history:
        history = await get_note_history(uuid, limit=history_limit, deps=deps)
    # A deleted note is only recoverable if its versions remain discoverable.
    if note is None and not history:
        return error_response(ErrorCode.NOTE_NOT_FOUND, f"Note not found: {note_id}")
    if note is not None and not (include_links or include_history):
        return note

    result: dict = {"note": note}
    if include_links:
        result["links"] = await get_note_links(uuid, deps=deps)
    if include_history:
        result["history"] = history
    return result


async def read_notes(
    targets: list[str],
    include_links: bool = False,
    include_history: bool = False,
    history_limit: int = 10,
    *,
    deps: Deps = DEFAULT_DEPS,
) -> dict:
    """Read notes by UUID or file path: one as read_note returns it, or a list of them."""
    note_ids = _resolve(targets, deps)
    if isinstance(note_ids, dict):
        return note_ids
    notes = []
    for note_id in note_ids:
        note = await read_note(note_id, include_links, include_history, history_limit, deps=deps)
        if is_error_response(note):
            return note
        notes.append(note)
    return notes[0] if len(targets) == 1 else make_list_envelope(notes)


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
    if all(value is None for value in (title, content, tags, category)):
        return error_response(
            ErrorCode.INVALID_INPUT, "Provide at least one of title, content, tags or category"
        )
    if title is not None and not title.strip():
        return error_response(ErrorCode.INVALID_INPUT, "title cannot be empty")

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


async def update_metadata(
    store: NoteStore,
    matches: list[NoteSummary],
    deps: Deps,
    *,
    tags: Callable[[NoteSummary], list[str]] | None = None,
    category: Callable[[NoteSummary], str] | None = None,
) -> dict:
    """Version each bulk edit and reindex saved files even after a partial failure."""
    if not matches:
        return {"updated_count": 0}
    git = deps.get_git()
    indexer = await deps.get_indexer()
    updated = 0
    try:
        for summary in matches:
            result = save_update(
                store,
                git,
                summary.id,
                tags=tags(summary) if tags else None,
                category=category(summary) if category else None,
                expected=summary,
            )
            if result.note is not None:
                updated += 1
            if not result.success:
                result.metadata["updated_count"] = updated
                return result.to_dict()
    finally:
        if updated:
            try:
                await indexer.index_all(retry_timeout=settings.interactive_retry_timeout)
            except Exception as e:
                logger.warning(f"Failed to index updated notes: {e}")
    return {"updated_count": updated}


async def delete_notes(targets: list[str], *, deps: Deps = DEFAULT_DEPS) -> dict:
    """Delete notes by UUID or file path, but none if one of them does not exist."""
    note_ids = _resolve(targets, deps)
    if isinstance(note_ids, dict):
        return note_ids
    store = deps.get_store()
    missing = [note_id for note_id in note_ids if store.locate(UUID(note_id)) is None]
    if missing:
        # A manual import does not touch the index. Discover once for the whole
        # batch, rather than scanning the tree for every unknown UUID.
        store.uuid_index.rebuild()
        missing = [note_id for note_id in missing if store.locate(UUID(note_id)) is None]
    if missing:
        return error_response(ErrorCode.NOTE_NOT_FOUND, f"Note not found: {', '.join(missing)}")
    deleted: list[dict] = []
    for note_id in note_ids:
        try:
            result = await delete_note(note_id, deps=deps)
        except Exception as e:
            if not deleted:
                raise
            result = error_response(ErrorCode.INTERNAL_ERROR, str(e) or type(e).__name__)
        if is_error_response(result):
            if deleted:
                done = ", ".join(note["deleted_id"] for note in deleted)
                result["message"] += f" (already deleted: {done})"
            return result
        deleted.append(result)
    return deleted[0] if len(targets) == 1 else make_list_envelope(deleted)


async def resolve_note(target: str, *, deps: Deps = DEFAULT_DEPS) -> dict:
    """Return the ID of the note that a UUID or file path names."""
    note_ids = _resolve([target], deps)
    return note_ids if isinstance(note_ids, dict) else {"id": note_ids[0]}


def _resolve(targets: list[str], deps: Deps) -> list[str] | dict:
    """The distinct note IDs that these UUIDs and file paths name, or an error."""
    note_ids: dict[str, None] = {}
    for target in targets:
        try:
            note_ids[str(UUID(target))] = None
            continue
        except ValueError:
            pass
        store = deps.get_store()
        here = store.id_at(Path(target))
        if here is None and os.path.lexists(target):
            # No other file may take the place of the one that is named, least of all
            # the original of a copy that is to be deleted.
            return _not_a_note(Path(target), store)
        # A relative path can also start in the notes directory or in its parent.
        paths = [root / target for root in (store.notes_dir, store.base_dir)]
        found = {note_id for note_id in (here, *map(store.id_at, paths)) if note_id is not None}
        if not found and (rejected := next(filter(os.path.lexists, paths), None)):
            return _not_a_note(rejected, store)
        if len(found) != 1:
            problem = "Ambiguous path" if found else "Not a note UUID or the path of a note"
            return error_response(ErrorCode.INVALID_INPUT, f"{problem}: {target}")
        note_ids[str(found.pop())] = None
    return list(note_ids)


def _not_a_note(path: Path, store: NoteStore) -> dict:
    """Say why an existing file is no note of this store."""
    reason = ""
    if path.is_file() and path.resolve().is_relative_to(store.notes_dir.resolve()):
        try:
            note_id = read_parsed_note(path).id
            reason = f" (its ID belongs to {store.get_note_path(note_id)})"
        except (NoteTooLargeError, ValueError) as e:
            reason = f" ({e})"
    return error_response(
        ErrorCode.INVALID_INPUT, f"Not a note in {store.notes_dir}: {path}{reason}"
    )
