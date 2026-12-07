"""Health and maintenance operations for notes.

Tools:
- reindex_notes: Force reindex all notes
- check_note_health: Check health of all notes
- get_embedding_status: Inspect the embedding configuration and index generations
"""

from typing import Any

from vector_core import list_embedding_generations

from mcp_notes.app import mcp
from mcp_notes.settings import settings
from mcp_notes.singletons import get_indexer, get_links, get_store


@mcp.tool()
async def reindex_notes() -> dict:
    """
    Force reindex all notes (useful after manual file edits).

    Returns:
        Index status
    """
    indexer = await get_indexer()

    status = await indexer.index_all(force=True)
    return status.model_dump(mode="json")


@mcp.tool()
async def check_note_health() -> dict:
    """
    Check health of all notes, reporting parse errors and issues.

    Returns:
        Health report with total notes, parse errors, and recommendations
    """
    store = get_store()
    links = get_links()

    # Get all notes (this populates parse errors)
    summaries = store.list_all()
    parse_errors = store.get_parse_errors()

    # Get broken links
    broken = links.get_all_broken_links()

    # Get orphans
    orphans = links.get_orphan_notes()

    health: dict[str, Any] = {
        "total_notes": len(summaries),
        "parse_errors": len(parse_errors),
        "broken_links": len(broken),
        "orphan_notes": len(orphans),
        "is_healthy": len(parse_errors) == 0 and len(broken) == 0,
    }

    # Add details if there are issues
    if parse_errors:
        health["parse_error_details"] = [
            {
                "path": str(e.path),
                "error_type": e.error_type,
                "message": e.message,
            }
            for e in parse_errors
        ]

    if broken:
        health["broken_link_details"] = [
            {
                "source_note_id": str(b.source_note_id),
                "source_note_title": b.source_note_title,
                "broken_target_id": str(b.broken_target_id),
            }
            for b in broken[:10]  # Limit to first 10
        ]
        if len(broken) > 10:
            health["broken_link_note"] = f"Showing first 10 of {len(broken)} broken links"

    return health


@mcp.tool()
async def get_embedding_status() -> dict:
    """
    Report the embedding configuration and index generations without changing them.

    Never contacts the embedding backend or starts a migration. matches_active
    is null when there is no active generation or the dimension is not yet known.

    Returns:
        Embedding settings, document fingerprint, generations, and whether the
        configured embedding space matches the active generation
    """
    indexer = await get_indexer()
    embedder = indexer.embedder
    logical_name = indexer.logical_collection_name
    identity = embedder.configured_identity() if embedder.dim > 0 else None
    generations = await list_embedding_generations(indexer.storage, logical_name)
    active = next((info for info in generations if info.active), None)

    matches_active = None
    if identity is not None and active is not None and active.identity is not None:
        matches_active = active.identity.matches_document_space(identity)

    return {
        "active_embedding_profile": settings.active_embedding_profile,
        "embedding_model": embedder.model,
        "embedding_dim": embedder.dim,
        "embedding_input_encoding": embedder.input_encoding,
        "embedding_cache_namespace": embedder.cache_namespace,
        "embedding_auto_migrate": settings.embedding_auto_migrate,
        "embedding_inline_migration_max_points": settings.embedding_inline_migration_max_points,
        "logical_collection_name": logical_name,
        "document_fingerprint": identity.document_fingerprint if identity else None,
        "matches_active": matches_active,
        "generations": [
            {
                "collection": info.collection,
                "active": info.active,
                "state": info.state,
                "epoch": info.epoch,
                "model": info.identity.model if info.identity else None,
                "dimension": info.identity.dimension if info.identity else None,
                "document_fingerprint": (
                    info.identity.document_fingerprint if info.identity else None
                ),
                "points": info.points,
                "copied_sources": info.copied_sources,
                "total_sources": info.total_sources,
                "previous_collection": info.previous_collection,
                "updated_at": info.updated_at,
            }
            for info in generations
        ],
    }
