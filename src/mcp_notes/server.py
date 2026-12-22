"""MCP Notes Server - Semantic note management with vector search."""

# Names imported here are re-exported; import order registers the tools.
# ruff: noqa: F401, I001

import json
import logging
from datetime import UTC, datetime

from vector_core import (
    UNSET,
    UnsetType,
    validate_limit,
)
from vector_core.errors import ErrorCode, error_response
from vector_core.glossary import (
    GlossaryNotFoundError,
    TermExistsError,
)

from mcp_notes.constants import validate_tag as _validate_tag
from mcp_notes.facts import (
    DuplicateFactError,
    FactNotFoundError,
    FactSource,
    SourceType,
)
from mcp_notes.models import (
    CategoryInfo,
    CategoryTree,
    NotesIndex,
    TagInfo,
)
from mcp_notes.settings import settings
from mcp_notes.singletons import (
    cleanup_async_resources,
    get_fact_indexer,
    get_fact_store,
    get_git,
    get_glossary_indexer,
    get_glossary_store,
    get_indexer,
    get_integrity_manager,
    get_links,
    get_note_service,
    get_search,
    get_store,
)
from mcp_notes.storage.filesystem import NoteNotFoundError

logger = logging.getLogger(__name__)

# Import mcp instance from app module (shared across tool modules)
from mcp_notes.app import mcp  # noqa: E402

# Import tool modules to register tools with mcp instance
# Note: tools/notes.py contains core note CRUD operations
from mcp_notes import tools  # noqa: E402, F401
from mcp_notes.ops import Deps, reports  # noqa: E402

# Re-export tools for backward compatibility with tests
from mcp_notes.tools.notes import (  # noqa: E402, F401
    create_note,
    read_note,
    update_note,
    delete_note,
)
from mcp_notes.tools.search import (  # noqa: E402, F401
    search_notes,
    list_notes,
    find_similar_notes,
)
from mcp_notes.tools.versioning import (  # noqa: E402, F401
    get_note_history,
    restore_note_version,
)
from mcp_notes.tools.links import get_note_links  # noqa: E402, F401
from mcp_notes.tools.tags import (  # noqa: E402, F401
    list_tags,
    rename_tag,
    merge_tags,
)
from mcp_notes.tools.categories import (  # noqa: E402, F401
    list_categories,
    move_category,
)
from mcp_notes.tools.health import (  # noqa: E402, F401
    reindex_notes,
    check_note_health,
    get_embedding_status,
)
from mcp_notes.tools.glossary import (  # noqa: E402, F401
    add_glossary_entry,
    lookup_term,
    search_glossary,
    list_glossary,
    update_glossary_entry,
    delete_glossary_entry,
)
from mcp_notes.tools.facts import (  # noqa: E402, F401
    add_fact,
    add_facts_batch,
    update_fact,
    delete_fact,
    query_facts,
    get_entity,
    list_facts,
    search_facts,
    index_facts,
    find_connections,
    get_neighbors,
)
from mcp_notes.tools.integrity import (  # noqa: E402, F401
    get_facts_with_stale_sources,
    get_source_statistics,
    check_fact_integrity,
    revalidate_fact_sources,
)


# ============= MCP Resources =============


def _report_deps() -> Deps:
    return Deps(get_store=get_store, get_links=get_links)


@mcp.resource("notes://index")
async def get_notes_index() -> str:
    """Full index of all notes."""
    return json.dumps(
        await reports.get_notes_index(deps=_report_deps()),
        ensure_ascii=False,
        separators=(",", ":"),
    )


@mcp.resource("notes://tags")
async def get_tags_resource() -> str:
    """All tags with counts."""
    return json.dumps(await reports.get_tags(deps=_report_deps()))


@mcp.resource("notes://categories")
async def get_categories_resource() -> str:
    """Category hierarchy with counts."""
    return json.dumps(
        await reports.get_categories(deps=_report_deps()), ensure_ascii=False, separators=(",", ":")
    )


@mcp.resource("notes://recent")
async def get_recent_notes() -> str:
    """Recently modified notes (last 20)."""
    return json.dumps(await reports.get_recent_notes(deps=_report_deps()))


@mcp.resource("notes://orphans")
async def get_orphan_notes() -> str:
    """Notes with no incoming links."""
    return json.dumps(await reports.get_orphan_notes(deps=_report_deps()))


@mcp.resource("notes://broken-links")
async def get_broken_links_resource() -> str:
    """All broken [[uuid]] references."""
    return json.dumps(await reports.get_broken_links(deps=_report_deps()))


@mcp.resource("notes://parse-errors")
async def get_parse_errors_resource() -> str:
    """Notes that failed to parse (corrupted or malformed)."""
    return json.dumps(await reports.get_parse_errors(deps=_report_deps()))


def main() -> None:
    """Run the existing stdio entry point without an import cycle."""
    from mcp_notes.__main__ import main as run  # noqa: PLC0415

    run()
