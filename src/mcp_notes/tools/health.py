"""Status and indexing tools."""

from vector_core.mcp import wrap_mcp_error_envelope

from mcp_notes.app import mcp
from mcp_notes.ops import Deps
from mcp_notes.ops import health as _ops
from mcp_notes.singletons import (
    get_fact_indexer,
    get_glossary_indexer,
    get_glossary_store,
    get_indexer,
    get_links,
    get_store,
)
from mcp_notes.tools import mutation
from mcp_notes.tools.annotations import MUTATING, READ_ONLY
from mcp_notes.tools.errors import report_exceptions


def _deps() -> Deps:
    # Resolved per call so patches of this module's getters take effect.
    return Deps(
        get_store=get_store,
        get_links=get_links,
        get_glossary_store=get_glossary_store,
        get_indexer=get_indexer,
        get_fact_indexer=get_fact_indexer,
        get_glossary_indexer=get_glossary_indexer,
        mutation_indexer=mutation.get_indexer,
    )


@mcp.tool(annotations=READ_ONLY)
@wrap_mcp_error_envelope
@report_exceptions
async def get_status() -> dict:
    """
    Report note health and the embedding configuration without changing anything.

    "health" covers parse errors, broken links and orphan notes. "embedding"
    covers the settings and index generations. Its matches_active is null when
    there is no active generation or the dimension is not yet known. If Qdrant
    is unavailable, its error says so.
    """
    return await _ops.get_status(deps=_deps())


@mcp.tool(annotations=MUTATING)
@wrap_mcp_error_envelope
@report_exceptions
async def index_notes(force: bool = False) -> dict:
    """
    Index notes, facts and glossary entries, such as after editing files externally.

    For facts and glossary entries, "indexed" counts only those that had changed.
    "parse_error_details" lists files that are no valid notes and were left out.

    Args:
        force: Rebuild everything instead of only indexing changes
    """
    return await _ops.index_notes(force=force, deps=_deps())
