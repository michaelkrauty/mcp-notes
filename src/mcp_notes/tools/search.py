"""Search and list tools for notes."""

from mcp_notes.app import mcp
from mcp_notes.ops import Deps
from mcp_notes.ops import search as _ops
from mcp_notes.singletons import get_search, get_store


def _deps() -> Deps:
    # Resolved per call so patches of this module's getters take effect.
    return Deps(get_store=get_store, get_search=get_search)


@mcp.tool()
async def search_notes(
    query: str = "",
    limit: int = 10,
    tags: list[str] | None = None,
    category: str | None = None,
    after: str | None = None,
    before: str | None = None,
    similar_to: str | None = None,
) -> list[dict]:
    """
    Search notes by meaning and keywords, or find notes similar to a given note.

    The query also accepts tag:, -tag: (exclude), category:, title:, after: and before:.

    Args:
        query: Search text with optional filters
        limit: Max results (up to 100)
        tags: Additional tag filters
        category: Additional category filter
        after: Created after this ISO date
        before: Created before this ISO date
        similar_to: Note UUID. Cannot be combined with query or filters
    """
    return await _ops.search_notes(
        query=query,
        limit=limit,
        tags=tags,
        category=category,
        after=after,
        before=before,
        similar_to=similar_to,
        deps=_deps(),
    )


@mcp.tool()
async def list_notes(
    tags: list[str] | None = None,
    category: str | None = None,
    sort_by: str = "modified",
    limit: int = 50,
) -> list[dict]:
    """
    List note summaries without searching.

    Args:
        tags: Filter by tags (all must match)
        category: Category path, including its children
        sort_by: "modified", "created" or "title"
        limit: Max results
    """
    return await _ops.list_notes(
        tags=tags, category=category, sort_by=sort_by, limit=limit, deps=_deps()
    )
