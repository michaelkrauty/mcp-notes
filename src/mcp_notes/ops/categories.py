"""Category management operations for notes.

Tools:
- list_categories: List all categories with note counts and hierarchy
- move_category: Move/rename a category
"""

from mcp_notes.models import CategoryInfo, CategoryTree
from mcp_notes.ops._deps import DEFAULT_DEPS, Deps
from mcp_notes.ops._mutation import collection_mutation, prepare_collection_mutation, preview
from mcp_notes.storage.slugify import slugify_category_path


async def list_categories(*, deps: Deps = DEFAULT_DEPS) -> dict:
    """List all categories with note counts and hierarchy."""
    store = deps.get_store()

    category_counts: dict[str, int] = {}
    for summary in store.list_all():
        if summary.category:
            category_counts[summary.category] = category_counts.get(summary.category, 0) + 1

    # Build flat list
    categories = [
        CategoryInfo(path=path, count=count, children=[])
        for path, count in sorted(category_counts.items())
    ]

    return CategoryTree(
        categories=categories,
        total_notes=store.count(),
    ).model_dump(mode="json")


@collection_mutation
async def move_category(
    old_path: str,
    new_path: str,
    *,
    dry_run: bool = False,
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

    if not dry_run:
        await prepare_collection_mutation(deps.mutation_indexer)
    matches = [
        s
        for s in store.list_all()
        if old_norm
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
        if deps.on_notes_changed:
            await deps.on_notes_changed()
        await indexer.index_all()
    return {"updated_count": len(matches)}
