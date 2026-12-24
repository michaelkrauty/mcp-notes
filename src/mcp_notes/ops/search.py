"""Search and list operations for notes.

Operations:
- search_notes: Hybrid semantic + keyword search, or notes similar to a given note
- list_notes: List notes with filtering

Facts and glossary entries are searched with the help of search_records.
"""

from collections.abc import Awaitable, Callable
from contextlib import suppress
from datetime import UTC, datetime
from typing import TYPE_CHECKING, Any
from uuid import UUID

from vector_core import validate_limit
from vector_core.cli_utils import make_list_envelope
from vector_core.errors import ErrorCode, error_response

from mcp_notes.constants import normalize_tag
from mcp_notes.ops._deps import DEFAULT_DEPS, Deps
from mcp_notes.settings import settings
from mcp_notes.storage.slugify import slugify_category_path

if TYPE_CHECKING:
    from mcp_notes.models import SearchResults

KEYWORDS_ONLY = "Embedding service unavailable; these are keyword matches only"


async def search_notes(  # noqa: PLR0911
    query: str = "",
    limit: int | None = None,
    tags: list[str] | None = None,
    category: str | None = None,
    after: str | None = None,
    before: str | None = None,
    similar_to: str | None = None,
    *,
    deps: Deps = DEFAULT_DEPS,
) -> dict:
    """Hybrid semantic + keyword search, or notes similar to a given note."""
    limit = validate_limit(limit, default=settings.search_limit_default, maximum=100)
    filtered = any((tags, category, after, before))

    if similar_to is not None:
        if query.strip() or filtered:
            return error_response(
                ErrorCode.INVALID_INPUT, "similar_to cannot be combined with query or filters"
            )
        try:
            source = UUID(similar_to)
        except ValueError:
            return error_response(ErrorCode.INVALID_UUID, f"Invalid UUID: {similar_to}")
        results = await (await deps.get_search()).find_similar(source, limit=limit + 1)
        if not results and deps.get_store().locate(source) is None:
            return error_response(ErrorCode.NOTE_NOT_FOUND, f"Note not found: {similar_to}")
    else:
        if not query.strip() and not filtered:
            return error_response(
                ErrorCode.INVALID_INPUT, "Provide a query, a filter or similar_to"
            )
        try:
            created_after, created_before = _date_range(query, after, before)
        except ValueError as e:
            return error_response(ErrorCode.INVALID_INPUT, str(e))
        results = await (await deps.get_search()).search(
            query=query,
            limit=limit + 1,
            tags=tags,
            category=category,
            after=created_after,
            before=created_before,
        )

    store = deps.get_store()
    hits = []
    for result in results[:limit]:
        # The index does not know where the file is now, or whether it still is.
        result.note.path = store.locate(result.note.id)
        hit = result.model_dump(mode="json")
        hits.append({**hit.pop("note"), **hit})
    return make_list_envelope(
        hits,
        truncated=len(results) > limit,
        notes=[KEYWORDS_ONLY] if results.degraded else None,
    )


def _date_range(
    query: str, after: str | None, before: str | None
) -> tuple[datetime | None, datetime | None]:
    """Check the dates given as arguments and in the query, and parse the former."""
    from mcp_notes.search.filters import parse_search_query  # noqa: PLC0415

    filters = parse_search_query(query)
    if filters.invalid_dates:
        raise ValueError(f"Invalid date: {', '.join(filters.invalid_dates)}. Use YYYY-MM-DD")
    start, end = _parse_date("after", after), _parse_date("before", before)
    first, last = start or filters.after, end or filters.before
    if first and last and first >= last:
        raise ValueError(f"after ({first:%Y-%m-%d}) must be earlier than before ({last:%Y-%m-%d})")
    return start, end


def _parse_date(field: str, value: str | None) -> datetime | None:
    """Parse an ISO date, optionally with a time, which is in UTC unless it says otherwise."""
    if value is None:
        return None
    try:
        parsed = datetime.fromisoformat(value)
    except ValueError:
        raise ValueError(f"Invalid {field} date: {value!r}. Use YYYY-MM-DD") from None
    return parsed if parsed.tzinfo else parsed.replace(tzinfo=UTC)


async def list_notes(
    tags: list[str] | None = None,
    category: str | None = None,
    sort_by: str = "modified",
    limit: int = 50,
    *,
    deps: Deps = DEFAULT_DEPS,
) -> dict:
    """List notes with optional filtering."""
    valid_sort_fields = ("modified", "created", "title")
    if sort_by not in valid_sort_fields:
        return error_response(
            ErrorCode.INVALID_INPUT,
            f"Invalid sort_by: {sort_by}. Valid values: {', '.join(valid_sort_fields)}",
        )

    store = deps.get_store()
    limit = validate_limit(limit, default=50)

    summaries = store.list_all()

    # Filter by tags (normalized to stored form: lowercase, hyphenated)
    if tags:
        tags_norm = [t for t in (normalize_tag(t) for t in tags) if t]
        summaries = [s for s in summaries if all(t in s.tags for t in tags_norm)]

    # Filter by category (exact match or child categories), normalized to the
    # stored slug form so a caller passing "Work"/"Finance" matches the stored
    # "work"/"finance" instead of silently returning nothing. "work" matches
    # "work" and "work/projects" but NOT "work-related".
    category_norm = slugify_category_path(category) if category else None
    if category_norm:
        summaries = [
            s
            for s in summaries
            if s.category
            and (s.category == category_norm or s.category.startswith(category_norm + "/"))
        ]

    # Sort
    if sort_by == "modified":
        summaries.sort(key=lambda s: s.modified, reverse=True)
    elif sort_by == "created":
        summaries.sort(key=lambda s: s.created, reverse=True)
    elif sort_by == "title":
        summaries.sort(key=lambda s: s.title.lower())

    return make_list_envelope(
        [s.model_dump(mode="json") for s in summaries[:limit]], truncated=len(summaries) > limit
    )


async def search_records(
    find: "Callable[..., Awaitable[SearchResults]]",
    read: Callable[[UUID], Any],
    missing: type[Exception],
    limit: int,
) -> dict:
    """Search for facts or glossary entries, and return those that are still stored.

    The index can have some that were deleted while it was unavailable. More hits
    are requested then, so that the next best ones take their place.
    """
    count = limit + 1
    while True:
        hits = await find(limit=count)
        records = []
        for hit in hits:
            with suppress(missing):
                records.append({**read(hit.note.id).to_dict(), "score": hit.score})
        if len(records) > limit or len(hits) < count:
            return make_list_envelope(
                records[:limit],
                truncated=len(records) > limit,
                notes=[KEYWORDS_ONLY] if hits.degraded else None,
            )
        count *= 2
