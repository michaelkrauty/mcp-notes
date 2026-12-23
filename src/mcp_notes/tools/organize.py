"""Tag and category tool."""

from typing import Literal

from mcp_notes.app import mcp
from mcp_notes.ops import Deps, categories, tags
from mcp_notes.singletons import get_git, get_indexer, get_store
from mcp_notes.tools import mutation
from mcp_notes.tools.validation import missing_arguments


def _deps() -> Deps:
    # Resolved per call so patches of this module's getters take effect.
    return Deps(
        get_store=get_store,
        get_git=get_git,
        get_indexer=get_indexer,
        mutation_indexer=mutation.get_indexer,
    )


@mcp.tool()
async def organize_notes(  # noqa: PLR0911
    action: Literal["list_tags", "rename_tag", "merge_tags", "list_categories", "move_category"],
    old_tag: str | None = None,
    new_tag: str | None = None,
    source_tags: list[str] | None = None,
    target_tag: str | None = None,
    old_path: str | None = None,
    new_path: str | None = None,
    dry_run: bool = False,
) -> list[dict] | dict:
    """
    List tags or categories with note counts, or rewrite them across all notes.

    Args:
        action: rename_tag needs old_tag and new_tag, merge_tags needs source_tags
            and target_tag, move_category needs old_path and new_path
        old_tag: Tag to rename
        new_tag: New tag name
        source_tags: Tags to merge
        target_tag: Tag to merge them into
        old_path: Category to move, including its children
        new_path: New category path
        dry_run: Return the affected notes without changing them
    """
    if action == "list_tags":
        return await tags.list_tags(deps=_deps())
    if action == "list_categories":
        return await categories.list_categories(deps=_deps())
    if action == "rename_tag":
        if old_tag is None or new_tag is None:
            return missing_arguments(action, old_tag=old_tag, new_tag=new_tag)
        return await tags.rename_tag(old_tag, new_tag, dry_run=dry_run, deps=_deps())
    if action == "merge_tags":
        if source_tags is None or target_tag is None:
            return missing_arguments(action, source_tags=source_tags, target_tag=target_tag)
        return await tags.merge_tags(source_tags, target_tag, dry_run=dry_run, deps=_deps())
    if old_path is None or new_path is None:
        return missing_arguments(action, old_path=old_path, new_path=new_path)
    return await categories.move_category(old_path, new_path, dry_run=dry_run, deps=_deps())
