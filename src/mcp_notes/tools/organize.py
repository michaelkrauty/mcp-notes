"""Tag and category tools."""

from typing import Literal

from vector_core.errors import ErrorCode, error_response
from vector_core.mcp import wrap_mcp_error_envelope

from mcp_notes.app import mcp
from mcp_notes.ops import Deps, categories, tags
from mcp_notes.singletons import get_git, get_indexer, get_store
from mcp_notes.tools import mutation
from mcp_notes.tools.annotations import DESTRUCTIVE, READ_ONLY
from mcp_notes.tools.errors import report_exceptions


def _deps() -> Deps:
    # Resolved per call so patches of this module's getters take effect.
    return Deps(
        get_store=get_store,
        get_git=get_git,
        get_indexer=get_indexer,
        mutation_indexer=mutation.get_indexer,
    )


@mcp.tool(annotations=READ_ONLY)
@wrap_mcp_error_envelope
@report_exceptions
async def list_organization(kind: Literal["tags", "categories"]) -> dict:
    """
    List all tags or categories with their note counts.

    Args:
        kind: What to list
    """
    if kind == "tags":
        return await tags.list_tags(deps=_deps())
    return await categories.list_categories(deps=_deps())


@mcp.tool(annotations=DESTRUCTIVE)
@wrap_mcp_error_envelope
@report_exceptions
async def organize_notes(
    kind: Literal["tag", "category"],
    sources: list[str],
    target: str,
    dry_run: bool = True,
) -> dict:
    """
    Rename or merge tags, or move a category, across all notes.

    Previews the affected notes unless dry_run is false.

    Args:
        kind: What to change
        sources: Tag to rename or tags to merge, or the one category to move
            with its children
        target: New tag or category path ("" moves a category to the top level)
        dry_run: Return the affected notes without changing them
    """
    if kind == "tag":
        return await tags.merge_tags(sources, target, dry_run=dry_run, deps=_deps())
    if len(sources) != 1:
        return error_response(
            ErrorCode.INVALID_INPUT, "sources must name exactly one category to move"
        )
    return await categories.move_category(sources[0], target, dry_run=dry_run, deps=_deps())
