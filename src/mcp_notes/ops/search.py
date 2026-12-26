"""Search and list operations for notes.

Operations:
- search_notes: Hybrid semantic + keyword search, or notes similar to a given note
- list_notes: List notes with filtering

Facts and glossary entries are searched with the help of search_records.
"""

from collections.abc import Awaitable, Callable
from contextlib import suppress
from datetime import UTC, datetime
from functools import cache, partial
from pathlib import Path
from typing import TYPE_CHECKING, Any
from uuid import UUID

from vector_core import validate_limit
from vector_core.cli_utils import make_list_envelope
from vector_core.errors import ErrorCode, error_response

from mcp_notes.constants import normalize_tag
from mcp_notes.ops._deps import DEFAULT_DEPS, Deps
from mcp_notes.settings import settings
from mcp_notes.storage.fileops import NoteTooLargeError
from mcp_notes.storage.parser import read_parsed_note
from mcp_notes.storage.slugify import slugify_category_path

if TYPE_CHECKING:
    from mcp_notes.models import SearchResult, SearchResults

KEYWORDS_ONLY = "Embedding service unavailable; these are keyword matches only"


async def search_notes(  # noqa: PLR0911
    query: str = "",
    limit: int | None = None,
    tags: list[str] | None = None,
    category: str | None = None,
    after: str | None = None,
    before: str | None = None,
    similar_to: str | None = None,
    files: bool = False,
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
        find = partial((await deps.get_search()).find_similar, source)
    else:
        if not query.strip() and not filtered:
            return error_response(
                ErrorCode.INVALID_INPUT, "Provide a query, a filter or similar_to"
            )
        try:
            created_after, created_before = _date_range(query, after, before)
        except ValueError as e:
            return error_response(ErrorCode.INVALID_INPUT, str(e))
        find = partial(
            (await deps.get_search()).search,
            query=query,
            mode="note" if files else "both",
            tags=tags,
            category=category,
            after=created_after,
            before=created_before,
        )

    from mcp_notes.indexing.indexer import notes_root_id  # noqa: PLC0415
    from mcp_notes.search.converters import NoteHit  # noqa: PLC0415

    store = deps.get_store()
    root = notes_root_id(store.base_dir)

    @cache
    def verified_path(note_id: UUID) -> Path | None:
        # locate skips discovery on a miss. A cached filename alone can't prove
        # the file still contains this note. Check it once across hits and pages.
        try:
            path = store.locate(note_id)
            if path is not None and path.is_file():
                read_parsed_note(path, note_id)
                return path
        except (OSError, ValueError, NoteTooLargeError):
            pass
        return None

    def local_path(hit: "SearchResult") -> Path | None:
        if isinstance(hit, NoteHit) and hit.notes_root not in (None, root):
            return None
        return verified_path(hit.note.id)

    def paths(hits: "SearchResults") -> list[str]:
        # Even after grouping by note, some hits have no file in this directory.
        found = (local_path(hit) for hit in hits)
        return list(dict.fromkeys(str(path) for path in found if path is not None))

    if files:
        output = await _available_results(find, paths, limit)
    else:
        results = await find(limit=limit + 1)
        hits = []
        for result in results[:limit]:
            # The index does not know where the file is now, or whether it still is.
            result.note.path = local_path(result)
            hit = result.model_dump(mode="json")
            hits.append({**hit.pop("note"), **hit})
        output = make_list_envelope(
            hits,
            truncated=len(results) > limit,
            notes=[KEYWORDS_ONLY] if results.degraded else None,
        )
    if similar_to is not None and not output["results"] and verified_path(source) is None:
        return error_response(ErrorCode.NOTE_NOT_FOUND, f"Note not found: {similar_to}")
    return output


def _date_range(
    query: str, after: str | None, before: str | None
) -> tuple[datetime | None, datetime | None]:
    """Validate and intersect dates given as arguments and in the query."""
    from mcp_notes.search.filters import parse_search_query  # noqa: PLC0415

    filters = parse_search_query(query)
    if filters.invalid_dates:
        raise ValueError(f"Invalid date: {', '.join(filters.invalid_dates)}. Use YYYY-MM-DD")
    filters.narrow_dates(_parse_date("after", after), _parse_date("before", before))
    first, last = filters.after, filters.before
    if first and last and first >= last:
        raise ValueError(f"after ({first:%Y-%m-%d}) must be earlier than before ({last:%Y-%m-%d})")
    return first, last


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

    def stored(hits: "SearchResults") -> list[dict]:
        records = []
        for hit in hits:
            with suppress(missing):
                records.append({**read(hit.note.id).to_dict(), "score": hit.score})
        return records

    return await _available_results(find, stored, limit)


async def _available_results(
    find: "Callable[..., Awaitable[SearchResults]]",
    collect: "Callable[[SearchResults], list[Any]]",
    limit: int,
) -> dict:
    """Count and limit the results still available, not their index candidates."""
    count = limit + 1
    while True:
        hits = await find(limit=count)
        records = collect(hits)
        if len(records) > limit or len(hits) < count:
            return make_list_envelope(
                records[:limit],
                truncated=len(records) > limit,
                notes=[KEYWORDS_ONLY] if hits.degraded else None,
            )
        count *= 2
