"""Tag management operations for notes.

Tools:
- list_tags: List all tags with note counts
- rename_tag: Rename a tag across all notes
- merge_tags: Merge multiple tags into one
"""

from vector_core.errors import ErrorCode, error_response

from mcp_notes.constants import normalize_tag
from mcp_notes.constants import validate_tag as _validate_tag
from mcp_notes.models import TagInfo
from mcp_notes.ops._deps import DEFAULT_DEPS, Deps
from mcp_notes.ops._mutation import collection_mutation, prepare_collection_mutation, preview


async def list_tags(*, deps: Deps = DEFAULT_DEPS) -> list[dict]:
    """List all tags with note counts."""
    store = deps.get_store()

    tag_counts: dict[str, int] = {}
    for summary in store.list_all():
        for tag in summary.tags:
            tag_counts[tag] = tag_counts.get(tag, 0) + 1

    tags = [TagInfo(name=name, count=count) for name, count in sorted(tag_counts.items())]

    return [t.model_dump(mode="json") for t in tags]


@collection_mutation
async def rename_tag(
    old_tag: str,
    new_tag: str,
    *,
    dry_run: bool = False,
    deps: Deps = DEFAULT_DEPS,
) -> dict:
    """Rename a tag across all notes."""
    # Normalize the source tag the same way tags are stored (lower, strip, and
    # space->hyphen) so a caller-supplied spaced tag still matches.
    old_normalized = normalize_tag(old_tag)
    if not old_normalized:
        return error_response(ErrorCode.VALIDATION_FAILED, "Old tag cannot be empty")

    # Validate new tag
    new_normalized, error = _validate_tag(new_tag)
    if error:
        return error_response(ErrorCode.VALIDATION_FAILED, f"Invalid new tag: {error}")

    return await _rewrite_tags({old_normalized}, new_normalized, deps, dry_run, merge=False)


@collection_mutation
async def merge_tags(
    source_tags: list[str],
    target_tag: str,
    *,
    dry_run: bool = False,
    deps: Deps = DEFAULT_DEPS,
) -> dict:
    """Merge multiple tags into one."""
    # Validate target tag
    target_normalized, error = _validate_tag(target_tag)
    if error:
        return error_response(ErrorCode.VALIDATION_FAILED, f"Invalid target tag: {error}")

    # Normalize source tags the same way tags are stored (lower, strip, and
    # space->hyphen) so caller-supplied spaced tags still match.
    source_normalized = [normalize_tag(t) for t in source_tags if t.strip()]
    if not source_normalized:
        return error_response(ErrorCode.VALIDATION_FAILED, "Source tags list cannot be empty")

    return await _rewrite_tags(set(source_normalized), target_normalized, deps, dry_run, merge=True)


async def _rewrite_tags(
    sources: set[str], target: str, deps: Deps, dry_run: bool, *, merge: bool
) -> dict:
    if not dry_run:
        await prepare_collection_mutation(deps.mutation_indexer)
    store = deps.get_store()
    matches = [s for s in store.list_all() if not sources.isdisjoint(s.tags)]
    if dry_run:
        return preview(matches)

    git = deps.get_git()
    indexer = await deps.get_indexer()
    for note in matches:
        if merge:
            tags = [t for t in note.tags if t not in sources]
            if target not in tags:
                tags.append(target)
        else:
            # Rename in place, retaining the first occurrence when tags collide.
            tags = list(dict.fromkeys(target if t in sources else t for t in note.tags))
        store.update(note_id=note.id, tags=tags)
        git.commit_update(note.id, note.title, path=store.get_note_path(note.id))

    if matches:
        if deps.on_notes_changed:
            await deps.on_notes_changed()
        await indexer.index_all()
    return {"updated_count": len(matches)}
