"""Fact graph tools, including source verification."""

from typing import Literal

from vector_core.errors import ErrorCode, error_response

from mcp_notes.app import mcp
from mcp_notes.ops import Deps
from mcp_notes.ops import facts as _ops
from mcp_notes.ops import integrity as _integrity
from mcp_notes.singletons import (
    get_fact_indexer,
    get_fact_store,
    get_integrity_manager,
    get_search,
)
from mcp_notes.tools import mutation
from mcp_notes.tools.validation import missing_arguments


def _deps() -> Deps:
    # Resolved per call so patches of this module's getters take effect.
    return Deps(
        get_fact_store=get_fact_store,
        get_search=get_search,
        get_fact_indexer=get_fact_indexer,
        get_integrity_manager=get_integrity_manager,
        mutation_indexer=mutation.get_indexer,
    )


@mcp.tool()
async def query_facts(
    query: str | None = None,
    subject: str | None = None,
    predicate: str | None = None,
    object: str | None = None,
    entity: str | None = None,
    neighbors_of: str | None = None,
    connect_from: str | None = None,
    connect_to: str | None = None,
    max_depth: int = 3,
    subject_type: str | None = None,
    object_type: str | None = None,
    min_confidence: float | None = None,
    valid_at: str | None = None,
    limit: int = 20,
) -> list[dict] | dict:
    """
    Search, filter or traverse facts (subject-predicate-object triples).

    Use only one of query, entity, neighbors_of or connect_from. Without them,
    the filters are matched exactly (case-insensitive), or all facts are listed.

    Args:
        query: Search by meaning. Does not accept filters
        subject: Filter by subject
        predicate: Filter by predicate
        object: Filter by object
        entity: Get every fact with this subject or object
        neighbors_of: Get every entity directly connected to this one
        connect_from: Find paths from this entity
        connect_to: Only return paths that end at this entity
        max_depth: Max facts in a path (1-10)
        subject_type: Filter by subject type. Also the type of entity,
            neighbors_of or connect_from
        object_type: Filter by object type. Also the type of connect_to
        min_confidence: Minimum confidence (0.0-1.0)
        valid_at: Valid on this date (YYYY-MM-DD)
        limit: Max results. Does not apply to entity or neighbors_of
    """
    return await _ops.find_facts(
        query=query,
        subject=subject,
        predicate=predicate,
        object=object,
        entity=entity,
        neighbors_of=neighbors_of,
        connect_from=connect_from,
        connect_to=connect_to,
        max_depth=max_depth,
        subject_type=subject_type,
        object_type=object_type,
        min_confidence=min_confidence,
        valid_at=valid_at,
        limit=limit,
        deps=_deps(),
    )


@mcp.tool()
async def manage_facts(  # noqa: PLR0911
    action: Literal["add", "add_batch", "update", "delete", "verify", "revalidate"],
    fact_id: str | None = None,
    subject: str | None = None,
    predicate: str | None = None,
    object: str | None = None,
    subject_type: str = "entity",
    object_type: str = "entity",
    context: str | None = None,
    confidence: float | None = None,
    valid_from: str | None = None,
    valid_to: str | None = None,
    source_type: str | None = None,
    source_id: str | None = None,
    source_path: str | None = None,
    source_hash: str | None = None,
    source_location: str | None = None,
    facts: list[dict] | None = None,
    status: str = "all",
    limit: int = 50,
) -> dict:
    """
    Add, change or delete facts, or check the sources they came from.

    Actions:
        add: Needs subject, predicate and object
        add_batch: Needs facts. Each row is committed independently
        update: Needs fact_id. Changes context, confidence, valid_from or valid_to
        delete: Needs fact_id
        verify: Check one fact_id, or get source statistics and facts with stale sources
        revalidate: Mark sources as current again after checking them. Needs
            source_id or source_type

    Args:
        action: Operation to run
        fact_id: Fact UUID
        subject: Subject entity, such as "Ada Lovelace"
        predicate: Relationship, such as "works_at"
        object: Object entity
        subject_type: Subject type, such as "person"
        object_type: Object type, such as "organization"
        context: Description of the circumstances ("" clears)
        confidence: 0.0-1.0 (new facts default to 1.0)
        valid_from: Start date, YYYY-MM-DD ("" clears)
        valid_to: End date, YYYY-MM-DD ("" clears)
        source_type: "note", "document", "glossary" or "manual"
        source_id: UUID of the source note or glossary entry
        source_path: Path of the source document
        source_hash: Content hash of the source document
        source_location: Location in the source, such as "page 3"
        facts: Rows for add_batch, with the same fields as add
        status: Stale sources to verify: "deleted", "modified" or "all"
        limit: Max stale facts to return
    """
    if action == "add":
        if subject is None or predicate is None or object is None:
            return missing_arguments(action, subject=subject, predicate=predicate, object=object)
        return await _ops.add_fact(
            subject=subject,
            predicate=predicate,
            object=object,
            subject_type=subject_type,
            object_type=object_type,
            context=context,
            confidence=1.0 if confidence is None else confidence,
            valid_from=valid_from,
            valid_to=valid_to,
            source_type=source_type,
            source_id=source_id,
            source_path=source_path,
            source_hash=source_hash,
            source_location=source_location,
            deps=_deps(),
        )
    if action == "add_batch":
        if facts is None:
            return missing_arguments(action, facts=facts)
        return await _ops.add_facts_batch(facts=facts, deps=_deps())
    if action == "verify":
        return await _integrity.verify_facts(
            fact_id=fact_id, status=status, limit=limit, deps=_deps()
        )
    if action == "revalidate":
        return await _integrity.revalidate_fact_sources(
            source_id=source_id, source_type=source_type, deps=_deps()
        )
    if fact_id is None:
        return missing_arguments(action, fact_id=fact_id)
    if action == "delete":
        return await _ops.delete_fact(fact_id=fact_id, deps=_deps())
    if any(value is not None for value in (subject, predicate, object)):
        return error_response(
            ErrorCode.INVALID_INPUT,
            "subject, predicate and object cannot be updated. Delete the fact and add a new one",
        )
    return await _ops.update_fact(
        fact_id=fact_id,
        context=context,
        confidence=confidence,
        valid_from=valid_from,
        valid_to=valid_to,
        deps=_deps(),
    )
