"""Category management operations for notes.

Operations:
- list_categories: List all categories with note counts
- move_category: Move/rename a category
"""

from collections import Counter

from vector_core.cli_utils import make_list_envelope
from vector_core.errors import ErrorCode, error_response

from mcp_notes.ops._deps import DEFAULT_DEPS, Deps
from mcp_notes.ops._mutation import collection_mutation, prepare_collection_mutation, preview
from mcp_notes.settings import settings
from mcp_notes.storage.slugify import slugify_category_path


async def list_categories(*, deps: Deps = DEFAULT_DEPS) -> dict:
    """List all categories with note counts. A child category has a count of its own."""
    counts = Counter(note.category for note in deps.get_store().list_all() if note.category)
    return make_list_envelope([{"path": path, "count": n} for path, n in sorted(counts.items())])


@collection_mutation
async def move_category(
    old_path: str,
    new_path: str,
    *,
    dry_run: bool = True,
    deps: Deps = DEFAULT_DEPS,
) -> dict:
    """Move/rename a category."""
    store = deps.get_store()

    # Normalize to the stored slug form: categories are slugified on write, so
    # a raw "Work"/"Work & Projects" old_path must be normalized the same way
    # or it matches nothing and the move silently does nothing. new_path is
    # normalized too so the rewritten prefix is deterministic (store.update
    # re-slugifies on write regardless).
    old_norm = slugify_category_path(old_path)
    new_norm = slugify_category_path(new_path)
    if not old_norm:
        return error_response(ErrorCode.VALIDATION_FAILED, "Source category cannot be empty")

    if not dry_run:
        await prepare_collection_mutation(deps.mutation_indexer)
    matches = [
        s
        for s in store.list_all()
        if old_norm != new_norm
        and s.category
        and (s.category == old_norm or s.category.startswith(old_norm + "/"))
    ]
    if dry_run:
        return preview(matches)

    git = deps.get_git()
    indexer = await deps.get_indexer()
    for summary in matches:
        assert summary.category is not None
        # Replace prefix (preserve the child suffix)
        new_category = new_norm + summary.category[len(old_norm) :]

        old_note_path = store.get_note_path(summary.id)
        store.update(
            note_id=summary.id,
            category=new_category,
        )
        new_note_path = store.get_note_path(summary.id)

        # A category change moves the note's file on disk, so record it
        # as a git move. Committing it as a plain update would stage the
        # new path without removing the old, leaving the note in history
        # at BOTH paths and the working tree dirty with an unstaged
        # deletion. Mirrors NoteService.update's move detection.
        if old_note_path and new_note_path and old_note_path != new_note_path:
            git.commit_move(old_note_path, new_note_path, summary.title)
        else:
            git.commit_update(summary.id, summary.title, path=new_note_path)

    if matches:
        await indexer.index_all(retry_timeout=settings.interactive_retry_timeout)
    return {"updated_count": len(matches)}
