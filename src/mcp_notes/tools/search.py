"""Search and list tools for notes."""

from typing import Literal

from vector_core.mcp import wrap_mcp_error_envelope

from mcp_notes.app import mcp
from mcp_notes.ops import Deps
from mcp_notes.ops import search as _ops
from mcp_notes.singletons import get_search, get_store
from mcp_notes.tools.annotations import READ_ONLY, Limit, SearchLimit
from mcp_notes.tools.errors import report_exceptions


def _deps() -> Deps:
    # Resolved per call so patches of this module's getters take effect.
    return Deps(get_store=get_store, get_search=get_search)


@mcp.tool(annotations=READ_ONLY)
@wrap_mcp_error_envelope
@report_exceptions
async def search_notes(
    query: str = "",
    limit: SearchLimit | None = None,
    tags: list[str] | None = None,
    category: str | None = None,
    after: str | None = None,
    before: str | None = None,
    similar_to: str | None = None,
    files: bool = False,
) -> dict:
    """
    Search notes by meaning and keywords, or find notes similar to a given note.

    The query also accepts tag:, -tag: (exclude), category:, title:, after: and before:.
    Quote a value with spaces, as in title:"release plan".

    Args:
        query: Search text with optional filters
        limit: Max results (default 10)
        tags: Additional tag filters
        category: Additional category filter, including its children
        after: Created on or after this date (YYYY-MM-DD)
        before: Created before this date (YYYY-MM-DD)
        similar_to: Note UUID. Cannot be combined with query or filters
        files: Return distinct local file paths instead of individual matches
    """
    return await _ops.search_notes(
        query=query,
        limit=limit,
        tags=tags,
        category=category,
        after=after,
        before=before,
        similar_to=similar_to,
        files=files,
        deps=_deps(),
    )


@mcp.tool(annotations=READ_ONLY)
@wrap_mcp_error_envelope
@report_exceptions
async def list_notes(
    tags: list[str] | None = None,
    category: str | None = None,
    sort_by: Literal["modified", "created", "title"] = "modified",
    limit: Limit = 50,
) -> dict:
    """
    List note summaries without searching.

    Args:
        tags: Filter by tags (all must match)
        category: Category path, including its children
        sort_by: Latest modified or created first, or by title
        limit: Max results
    """
    return await _ops.list_notes(
        tags=tags, category=category, sort_by=sort_by, limit=limit, deps=_deps()
    )
