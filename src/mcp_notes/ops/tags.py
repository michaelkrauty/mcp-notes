"""Tag management operations for notes.

Operations:
- list_tags: List all tags with note counts
- merge_tags: Rename a tag, or merge several into one, across all notes
"""

from collections import Counter

from vector_core.cli_utils import make_list_envelope
from vector_core.errors import ErrorCode, error_response

from mcp_notes.constants import normalize_tag
from mcp_notes.constants import validate_tag as _validate_tag
from mcp_notes.ops._deps import DEFAULT_DEPS, Deps
from mcp_notes.ops._mutation import collection_mutation, prepare_collection_mutation, preview
from mcp_notes.settings import settings


async def list_tags(*, deps: Deps = DEFAULT_DEPS) -> dict:
    """List all tags with note counts."""
    counts = Counter(tag for note in deps.get_store().list_all() for tag in note.tags)
    return make_list_envelope([{"name": name, "count": n} for name, n in sorted(counts.items())])


@collection_mutation
async def merge_tags(
    source_tags: list[str],
    target_tag: str,
    *,
    dry_run: bool = True,
    deps: Deps = DEFAULT_DEPS,
) -> dict:
    """Replace the source tags by the target in every note that has one of them."""
    target, error = _validate_tag(target_tag)
    if error:
        return error_response(ErrorCode.VALIDATION_FAILED, f"Invalid target tag: {error}")

    # Normalize source tags the same way tags are stored (lower, strip, and
    # space->hyphen) so caller-supplied spaced tags still match.
    sources = {normalize_tag(tag) for tag in source_tags}
    if not sources or "" in sources:
        return error_response(ErrorCode.VALIDATION_FAILED, "Source tags cannot be empty")
    sources.discard(target)

    if not dry_run:
        await prepare_collection_mutation(deps.mutation_indexer)
    store = deps.get_store()
    matches = [note for note in store.list_all() if not sources.isdisjoint(note.tags)]
    if dry_run:
        return preview(matches)

    git = deps.get_git()
    indexer = await deps.get_indexer()
    for note in matches:
        # Replace in place, retaining the first occurrence when tags collide.
        tags = list(dict.fromkeys(target if tag in sources else tag for tag in note.tags))
        store.update(note_id=note.id, tags=tags)
        git.commit_update(note.id, note.title, path=store.get_note_path(note.id))

    if matches:
        await indexer.index_all(retry_timeout=settings.interactive_retry_timeout)
    return {"updated_count": len(matches)}
