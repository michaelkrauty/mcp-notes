"""Source integrity operations for facts.

Tools:
- get_facts_with_stale_sources: Get facts with stale sources
- get_source_statistics: Get statistics about fact source integrity
- check_fact_integrity: Check integrity of a specific fact's sources
- revalidate_fact_sources: Reset sources back to active after verification
"""

from mcp_notes.app import mcp
from mcp_notes.ops import Deps
from mcp_notes.ops import integrity as _ops
from mcp_notes.singletons import get_integrity_manager


def _deps() -> Deps:
    # Resolved per call so patches of this module's getters take effect.
    return Deps(
        get_integrity_manager=get_integrity_manager,
    )


@mcp.tool()
async def get_facts_with_stale_sources(
    status: str = "all",
    limit: int = 50,
) -> list[dict]:
    """
    Get facts with stale (deleted or modified) sources.

    Useful for identifying facts that may need review or re-verification.

    Args:
        status: Filter by source status: "deleted", "modified", or "all" (default)
        limit: Max results (default 50, max 100)

    Returns:
        List of facts with stale sources, or a single-item list with an error
        dict if status is not one of the supported values.
    """
    return await _ops.get_facts_with_stale_sources(status=status, limit=limit, deps=_deps())


@mcp.tool()
async def get_source_statistics() -> dict:
    """
    Get statistics about fact source integrity.

    Returns counts of sources by status across all facts.

    Returns:
        Dict with source counts by status and integrity score
    """
    return await _ops.get_source_statistics(deps=_deps())


@mcp.tool()
async def check_fact_integrity(fact_id: str) -> dict:
    """
    Check integrity of a specific fact's sources.

    Returns breakdown of source statuses for the fact.

    Args:
        fact_id: Fact UUID string

    Returns:
        IntegrityCheckResult with source status breakdown
    """
    return await _ops.check_fact_integrity(fact_id=fact_id, deps=_deps())


@mcp.tool()
async def revalidate_fact_sources(
    source_id: str | None = None,
    source_type: str | None = None,
) -> dict:
    """
    Reset modified/deleted sources back to active after re-verification.

    Use this after manually verifying that sources are still valid.

    Args:
        source_id: Optional source UUID to revalidate (e.g., a note or glossary entry UUID)
        source_type: Optional source type filter ("note", "glossary", "document")

    Returns:
        Count of sources revalidated
    """
    return await _ops.revalidate_fact_sources(
        source_id=source_id, source_type=source_type, deps=_deps()
    )
