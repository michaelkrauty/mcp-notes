"""Source integrity operations for facts.

Operations:
- verify_facts: Check one fact, or report statistics and facts with stale sources
- revalidate_fact_sources: Reset sources back to active after verification
"""

import logging
from datetime import UTC, datetime
from typing import TYPE_CHECKING, Any
from uuid import UUID

from vector_core import validate_limit
from vector_core.cli_utils import make_list_envelope
from vector_core.errors import ErrorCode, error_response

from mcp_notes.facts import FactNotFoundError, SourceStatus, SourceType
from mcp_notes.ops._deps import DEFAULT_DEPS, Deps
from mcp_notes.ops._mutation import collection_mutation, prepare_collection_mutation
from mcp_notes.ops.errors import is_outage
from mcp_notes.ops.facts import index_facts

if TYPE_CHECKING:
    from mcp_notes.facts import Fact, FactStore

logger = logging.getLogger(__name__)

DEFAULT_LIMIT = 50
INDEX_OUTDATED = "The search index could not be updated. Index again once its services are back"


async def verify_facts(
    fact_id: str | None = None,
    status: str = "all",
    limit: int = DEFAULT_LIMIT,
    *,
    deps: Deps = DEFAULT_DEPS,
) -> dict:
    """Check one fact's sources, or report statistics and facts with stale sources."""
    valid_statuses = ("deleted", "modified", "all")
    if status not in valid_statuses:
        return error_response(
            ErrorCode.INVALID_INPUT,
            f"Invalid status: {status}. Valid values: {', '.join(valid_statuses)}",
        )
    if fact_id is not None:
        if status != "all" or limit != DEFAULT_LIMIT:
            return error_response(
                ErrorCode.INVALID_INPUT, "fact_id cannot be combined with status or limit"
            )
        return await _check_fact(fact_id, deps)

    integrity = deps.get_integrity_manager()
    limit = validate_limit(limit, default=DEFAULT_LIMIT)
    # A fact can have both deleted and modified sources
    stale = {}
    if status in ("deleted", "all"):
        for fact in integrity.get_facts_with_deleted_sources(limit=limit + 1):
            stale[fact.id] = fact
    if status in ("modified", "all"):
        for fact in integrity.get_facts_with_modified_sources(limit=limit + 1):
            stale.setdefault(fact.id, fact)

    statistics = integrity.get_source_statistics()
    total = statistics.get("total_sources", 0)
    by_status = statistics.get("by_status", {})
    return make_list_envelope(
        [fact.to_dict() for fact in list(stale.values())[:limit]],
        truncated=len(stale) > limit,
        statistics={
            "total_sources": total,
            "by_status": by_status,
            "by_type": statistics.get("by_type", {}),
            "integrity_score": round(by_status.get("active", 0) / total, 4) if total else 1.0,
            "needs_attention": by_status.get("deleted", 0) + by_status.get("modified", 0),
        },
    )


async def _check_fact(fact_id: str, deps: Deps) -> dict:
    """Count the sources of a fact by status."""
    try:
        uuid = UUID(fact_id)
        deps.get_fact_store().read(uuid)
    except ValueError:
        return error_response(ErrorCode.INVALID_UUID, f"Invalid UUID: {fact_id}")
    except FactNotFoundError:
        return error_response(ErrorCode.FACT_NOT_FOUND, f"Fact not found: {fact_id}")
    return {"id": str(uuid), **deps.get_integrity_manager().check_fact_integrity(uuid).to_dict()}


@collection_mutation
async def revalidate_fact_sources(
    fact_id: str | None = None,
    source_id: str | None = None,
    source_type: str | None = None,
    *,
    deps: Deps = DEFAULT_DEPS,
) -> dict:
    """Reset modified/deleted sources back to active after re-verification.

    The index holds the status of a fact's sources too, so the facts that this
    changes are indexed again. An outage leaves that to the next index pass.
    """
    selectors = {"fact_id": fact_id, "source_id": source_id, "source_type": source_type}
    given = {name: value for name, value in selectors.items() if value is not None}
    if error := _selection_error(given):
        return error_response(ErrorCode.INVALID_INPUT, error)
    try:
        fact_uuid, source_uuid = (
            UUID(given[name]) if name in given else None for name in ("fact_id", "source_id")
        )
    except ValueError:
        invalid = given.get("fact_id", source_id)
        return error_response(ErrorCode.INVALID_UUID, f"Invalid UUID: {invalid}")
    kind = SourceType(source_type) if source_type is not None else None

    indexable = await _keep_index_passes_out(deps)
    store = deps.get_fact_store()
    if fact_uuid is None:
        cited = store.get_facts_by_source(source_type=kind, source_id=source_uuid)
    else:
        try:
            cited = [store.read(fact_uuid)]
        except FactNotFoundError:
            return error_response(ErrorCode.FACT_NOT_FOUND, f"Fact not found: {fact_id}")
    changed = [fact.id for fact in cited if _has_stale_source(fact, kind, source_uuid)]
    if fact_uuid is None:
        integrity = deps.get_integrity_manager()
        count = integrity.revalidate_sources(source_type=kind, source_id=source_uuid)
    else:
        count = _revalidate_fact(store, fact_uuid)

    result: dict[str, Any] = {"revalidated_count": count}
    if changed and not (indexable and await index_facts([store.read(i) for i in changed], deps)):
        result["notes"] = [INDEX_OUTDATED]
    return result


def _selection_error(given: dict[str, str]) -> str | None:
    """Say what is wrong with the arguments that select sources, if anything."""
    if not given:
        return (
            "Provide a fact_id, or a source_id or source_type. Refusing to "
            "revalidate (reset to active) every fact source at once."
        )
    for name, value in given.items():
        if not value.strip():
            # Ignoring it would select more than the caller meant.
            return f"{name} cannot be empty"
    if "fact_id" in given and len(given) > 1:
        return "fact_id cannot be combined with source_id or source_type"
    source_type = given.get("source_type", "note")
    if source_type not in SourceType:
        kinds = ", ".join(kind.value for kind in SourceType)
        return f"Invalid source_type: {source_type}. Must be one of: {kinds}"
    return None


async def _keep_index_passes_out(deps: Deps) -> bool:
    """Take the lock of the index, or return False if an outage prevents it.

    A pass that runs at the same time could write the old status after the
    new one is stored. During an outage none can.
    """
    try:
        await prepare_collection_mutation(deps.mutation_indexer)
    except Exception as e:
        if not is_outage(e):
            raise
        logger.warning(f"The search index is unavailable: {e}")
        return False
    return True


def _has_stale_source(
    fact: "Fact", source_type: SourceType | None = None, source_id: UUID | None = None
) -> bool:
    """Whether a source that matches is not marked as current."""
    return any(
        source.status != SourceStatus.ACTIVE
        and source_type in (None, source.source_type)
        and source_id in (None, source.source_id)
        for source in fact.sources
    )


def _revalidate_fact(store: "FactStore", fact_id: UUID) -> int:
    """Mark the sources of one fact as current, and return how many it has.

    FactStore selects sources only by what they refer to, and would mark them for
    every other fact that cites them too, although those were not checked.
    """
    now = datetime.now(UTC).isoformat()
    active = SourceStatus.ACTIVE.value
    connection = store._get_conn()
    with connection:
        # The indexed fact shows the status of its sources, so it has changed too.
        connection.execute(
            "UPDATE facts SET modified = ? WHERE id IN "
            "(SELECT fact_id FROM fact_sources WHERE fact_id = ? AND status != ?)",
            (now, str(fact_id), active),
        )
        return connection.execute(
            "UPDATE fact_sources SET status = ?, verified_at = ? WHERE fact_id = ?",
            (active, now, str(fact_id)),
        ).rowcount
