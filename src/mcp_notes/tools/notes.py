"""Note CRUD tools, including links and version history."""

from vector_core.errors import ErrorCode, error_response
from vector_core.mcp import wrap_mcp_error_envelope

from mcp_notes.app import mcp
from mcp_notes.ops import Deps
from mcp_notes.ops import notes as _ops
from mcp_notes.ops import versioning as _versioning
from mcp_notes.singletons import get_git, get_indexer, get_links, get_note_service, get_store
from mcp_notes.tools import mutation
from mcp_notes.tools.annotations import DESTRUCTIVE, MUTATING, READ_ONLY, Limit
from mcp_notes.tools.errors import report_exceptions


def _deps() -> Deps:
    # Resolved per call so patches of this module's getters take effect.
    return Deps(
        get_store=get_store,
        get_git=get_git,
        get_links=get_links,
        get_indexer=get_indexer,
        get_note_service=get_note_service,
        mutation_indexer=mutation.get_indexer,
    )


@mcp.tool(annotations=READ_ONLY)
@wrap_mcp_error_envelope
@report_exceptions
async def read_note(
    note_id: str,
    include_links: bool = False,
    include_history: bool = False,
    history_limit: Limit = 10,
) -> dict:
    """
    Read a note by UUID.

    Returns the note itself, or {"note", "links", "history"} with the requested
    parts when links or history are included. For a deleted note, include_history
    returns a null "note" and the versions it can be restored from.

    Args:
        note_id: Note UUID
        include_links: Add outgoing, incoming and broken links
        include_history: Add git versions, newest first
        history_limit: Max versions
    """
    return await _ops.read_note(
        note_id=note_id,
        include_links=include_links,
        include_history=include_history,
        history_limit=history_limit,
        deps=_deps(),
    )


@mcp.tool(annotations=MUTATING)
@wrap_mcp_error_envelope
@report_exceptions
async def create_note(
    title: str,
    content: str,
    tags: list[str] | None = None,
    category: str | None = None,
) -> dict:
    """
    Create a note and return it with its new UUID.

    Args:
        title: Note title
        content: Markdown body. Link other notes with [[uuid]]
        tags: Tags (lowercase, hyphenated)
        category: Category path, such as "work/projects"
    """
    return await _ops.create_note(
        title=title, content=content, tags=tags, category=category, deps=_deps()
    )


@mcp.tool(annotations=DESTRUCTIVE)
@wrap_mcp_error_envelope
@report_exceptions
async def update_note(
    note_id: str,
    title: str | None = None,
    content: str | None = None,
    tags: list[str] | None = None,
    category: str | None = None,
    restore_version: str | None = None,
) -> dict:
    """
    Change the supplied fields of a note, or restore an earlier version.

    Args:
        note_id: Note UUID
        title: New title
        content: New Markdown body, replacing the old one
        tags: New tags, replacing the old ones ([] clears)
        category: New category path ("" clears)
        restore_version: Commit SHA from read_note history. Also recovers a
            deleted note. Cannot be combined with other fields
    """
    if restore_version is None:
        return await _ops.update_note(
            note_id=note_id,
            title=title,
            content=content,
            tags=tags,
            category=category,
            deps=_deps(),
        )
    if any(value is not None for value in (title, content, tags, category)):
        return error_response(
            ErrorCode.INVALID_INPUT, "restore_version cannot be combined with field edits"
        )
    return await _versioning.restore_note_version(
        note_id=note_id, version_id=restore_version, deps=_deps()
    )


@mcp.tool(annotations=DESTRUCTIVE)
@wrap_mcp_error_envelope
@report_exceptions
async def delete_note(note_id: str) -> dict:
    """
    Delete a note. It stays recoverable from git history.

    Args:
        note_id: Note UUID
    """
    return await _ops.delete_note(note_id=note_id, deps=_deps())
