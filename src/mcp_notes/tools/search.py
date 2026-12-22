"""Search and list operations for notes.

Tools:
- search_notes: Hybrid semantic + keyword search
- list_notes: List notes with filtering
- find_similar_notes: Find semantically similar notes
"""

from mcp_notes.app import mcp
from mcp_notes.ops import Deps
from mcp_notes.ops import search as _ops
from mcp_notes.singletons import get_search, get_store


def _deps() -> Deps:
    # Resolved per call so patches of this module's getters take effect.
    return Deps(
        get_store=get_store,
        get_search=get_search,
    )


@mcp.tool()
async def search_notes(
    query: str,
    limit: int = 10,
    tags: list[str] | None = None,
    category: str | None = None,
    after: str | None = None,
    before: str | None = None,
) -> list[dict]:
    """
    Hybrid semantic + keyword search across all notes.

    Query syntax supports filters:
    - tag:tagname - Filter by tag
    - category:path - Filter by category
    - after:YYYY-MM-DD - Created after date
    - before:YYYY-MM-DD - Created before date
    - title:text - Title contains text

    Args:
        query: Search query with optional filters
        limit: Max results (default 10, max 100)
        tags: Additional tag filters
        category: Additional category filter
        after: Created after date (ISO format)
        before: Created before date (ISO format)

    Returns:
        List of search results
    """
    return await _ops.search_notes(
        query=query,
        limit=limit,
        tags=tags,
        category=category,
        after=after,
        before=before,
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
    List notes with optional filtering.

    Args:
        tags: Filter by tags (all must match)
        category: Filter by category prefix
        sort_by: Sort field - "modified" (default), "created", or "title"
        limit: Max results (default 50, max 100)

    Returns:
        List of note summaries, or a single-item list with an error dict if
        sort_by is not one of the supported fields.
    """
    return await _ops.list_notes(
        tags=tags, category=category, sort_by=sort_by, limit=limit, deps=_deps()
    )


@mcp.tool()
async def find_similar_notes(note_id: str, limit: int = 5) -> list[dict]:
    """
    Find notes semantically similar to the given note.

    Args:
        note_id: Source note UUID string
        limit: Max results (default 5, max 100)

    Returns:
        List of similar notes
    """
    return await _ops.find_similar_notes(note_id=note_id, limit=limit, deps=_deps())
