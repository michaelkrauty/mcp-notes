"""Health and maintenance operations for notes.

Operations:
- index_notes: Index notes, facts and glossary entries
- check_note_health: Check health of all notes
- get_embedding_status: Inspect the embedding configuration and index generations
- get_status: Combine note health and embedding status
"""

from typing import Any

from vector_core import list_embedding_generations
from vector_core.errors import EmbeddingServiceError, public_url

from mcp_notes.ops._deps import DEFAULT_DEPS, Deps
from mcp_notes.ops._mutation import collection_mutation, prepare_collection_mutation
from mcp_notes.ops.errors import error_code
from mcp_notes.settings import settings

MAX_ORPHAN_DETAILS = 20


@collection_mutation
async def index_notes(force: bool = False, *, deps: Deps = DEFAULT_DEPS) -> dict:
    """Index notes, facts and glossary entries, incrementally unless forced.

    ``indexed`` counts the facts and entries that this call indexed, so 0 means
    that all of them were up to date. If the embedding service becomes
    unavailable, what comes after that is None.
    """
    # Hold one lock across all three passes so they target the same generation.
    await prepare_collection_mutation(deps.mutation_indexer)
    notes = await (await deps.get_indexer()).index_all(force=force)
    result: dict[str, Any] = {
        "notes": notes.model_dump(mode="json"),
        "facts": None,
        "glossary": None,
        "index_healthy": notes.index_healthy,
    }
    if notes.error is not None:
        return result

    facts = await (await deps.get_fact_indexer()).index_all(force=force)
    result["facts"] = facts
    glossary: dict[str, Any] = {"total": deps.get_glossary_store().count()}
    result["glossary"] = glossary
    try:
        glossary["indexed"] = await (await deps.get_glossary_indexer()).index_all(force=force)
    except EmbeddingServiceError as e:
        glossary["error"] = str(e)
    if facts.get("failed") or "error" in glossary:
        result["index_healthy"] = False
    return result


async def check_note_health(*, deps: Deps = DEFAULT_DEPS) -> dict:
    """Check health of all notes, reporting parse errors and issues."""
    store = deps.get_store()
    links = deps.get_links()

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
        health["parse_error_details"] = [e.to_dict() for e in parse_errors]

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

    if orphans:
        health["orphan_note_details"] = [
            {"id": str(note.id), "title": note.title} for note in orphans[:MAX_ORPHAN_DETAILS]
        ]
        if len(orphans) > MAX_ORPHAN_DETAILS:
            health["orphan_note_note"] = (
                f"Showing first {MAX_ORPHAN_DETAILS} of {len(orphans)} orphan notes"
            )

    return health


async def get_embedding_status(*, deps: Deps = DEFAULT_DEPS) -> dict:
    """Report the embedding configuration and index generations without changing them.

    If Qdrant fails, ``error`` says so and there are no generations.
    """
    indexer = await deps.get_indexer()
    embedder = indexer.embedder
    logical_name = indexer.logical_collection_name
    identity = embedder.configured_identity() if embedder.dim > 0 else None
    error = None
    try:
        generations = await list_embedding_generations(indexer.storage, logical_name)
    except Exception as e:
        if error_code(e) != "qdrant_error":
            raise
        generations = []
        url = public_url(indexer.storage.url)
        error = f"Qdrant at {url} is unavailable: {str(e) or type(e).__name__}"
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
        **({"error": error} if error else {}),
    }


async def get_status(*, deps: Deps = DEFAULT_DEPS) -> dict:
    """Combine note health with the embedding configuration."""
    return {
        "health": await check_note_health(deps=deps),
        "embedding": await get_embedding_status(deps=deps),
    }
