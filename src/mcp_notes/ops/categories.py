"""Category management operations for notes.

Operations:
- list_categories: List all categories with note counts
- move_category: Move/rename a category
"""

from collections import Counter

from vector_core.cli_utils import make_list_envelope
from vector_core.errors import ErrorCode, error_response

from mcp_notes.models import NoteSummary
from mcp_notes.ops._deps import DEFAULT_DEPS, Deps
from mcp_notes.ops._mutation import collection_mutation, prepare_collection_mutation, preview
from mcp_notes.ops.notes import update_metadata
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

    def moved(summary: NoteSummary) -> str:
        assert summary.category is not None
        # Replace prefix (preserve the child suffix)
        return new_norm + summary.category[len(old_norm) :]

    return await update_metadata(store, matches, deps, category=moved)
