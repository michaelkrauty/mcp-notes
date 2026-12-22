"""Note reports, returned as data for both command line and MCP resources."""

from datetime import UTC, datetime

from mcp_notes.models import NotesIndex
from mcp_notes.ops._deps import DEFAULT_DEPS, Deps
from mcp_notes.ops.categories import list_categories as get_categories
from mcp_notes.ops.tags import list_tags as get_tags

__all__ = [
    "get_notes_index",
    "get_tags",
    "get_categories",
    "get_recent_notes",
    "get_orphan_notes",
    "get_broken_links",
    "get_parse_errors",
]


async def get_notes_index(*, deps: Deps = DEFAULT_DEPS) -> dict:
    summaries = deps.get_store().list_all()
    return NotesIndex(
        notes=summaries, total=len(summaries), last_indexed=datetime.now(UTC)
    ).model_dump(mode="json")


async def get_recent_notes(limit: int = 20, *, deps: Deps = DEFAULT_DEPS) -> list[dict]:
    summaries = deps.get_store().list_all()
    summaries.sort(key=lambda s: s.modified, reverse=True)
    return [s.model_dump(mode="json") for s in summaries[:limit]]


async def get_orphan_notes(*, deps: Deps = DEFAULT_DEPS) -> list[dict]:
    return [s.model_dump(mode="json") for s in deps.get_links().get_orphan_notes()]


async def get_broken_links(*, deps: Deps = DEFAULT_DEPS) -> list[dict]:
    return [b.model_dump(mode="json") for b in deps.get_links().get_all_broken_links()]


async def get_parse_errors(*, deps: Deps = DEFAULT_DEPS) -> list[dict]:
    store = deps.get_store()
    store.list_all()  # Populate the parse error cache.
    return [
        {"path": str(e.path), "error_type": e.error_type, "message": e.message}
        for e in store.get_parse_errors()
    ]
