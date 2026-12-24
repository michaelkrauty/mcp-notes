"""Fact graph tools, including source verification."""

from typing import Annotated, Any, Literal, cast

from pydantic import BaseModel, ConfigDict, Field, SkipValidation
from vector_core.mcp import wrap_mcp_error_envelope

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
from mcp_notes.tools.annotations import (
    DESTRUCTIVE,
    MUTATING,
    READ_ONLY,
    Confidence,
    Limit,
)
from mcp_notes.tools.errors import report_exceptions

SourceKind = Literal["note", "document", "glossary", "manual"]


class FactInput(BaseModel):
    """A fact to add, optionally with the source it came from."""

    model_config = ConfigDict(extra="forbid")

    subject: str = Field(description='Subject entity, such as "Ada Lovelace"')
    predicate: str = Field(description='Relationship, such as "works_at"')
    object: str = Field(description="Object entity")
    subject_type: str = Field("entity", description='Such as "person"')
    object_type: str = Field("entity", description='Such as "organization"')
    context: str | None = Field(None, description="Description of the circumstances")
    confidence: Confidence = 1.0
    valid_from: str | None = Field(None, description="Start date, YYYY-MM-DD")
    valid_to: str | None = Field(None, description="End date, YYYY-MM-DD")
    source_type: SourceKind | None = Field(None, description="Needed for the other source fields")
    source_id: str | None = Field(None, description="UUID of the source note or glossary entry")
    source_path: str | None = Field(None, description="Path of the source document")
    source_hash: str | None = Field(None, description="Content hash of the source document")
    source_location: str | None = Field(None, description='Such as "page 3"')


def _deps() -> Deps:
    # Resolved per call so patches of this module's getters take effect.
    return Deps(
        get_fact_store=get_fact_store,
        get_search=get_search,
        get_fact_indexer=get_fact_indexer,
        get_integrity_manager=get_integrity_manager,
        mutation_indexer=mutation.get_indexer,
    )


@mcp.tool(annotations=READ_ONLY)
@wrap_mcp_error_envelope
@report_exceptions
async def query_facts(
    query: str | None = None,
    subject: str | None = None,
    predicate: str | None = None,
    object: str | None = None,
    entity: str | None = None,
    neighbors_of: str | None = None,
    connect_from: str | None = None,
    connect_to: str | None = None,
    max_depth: int | None = None,
    subject_type: str | None = None,
    object_type: str | None = None,
    min_confidence: Confidence | None = None,
    valid_at: str | None = None,
    limit: Limit = 20,
) -> dict:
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
        max_depth: Max facts in a path (1-10, default 3)
        subject_type: Filter by subject type. Also the type of entity,
            neighbors_of or connect_from
        object_type: Filter by object type. Also the type of connect_to
        min_confidence: Minimum confidence
        valid_at: Valid on this date (YYYY-MM-DD)
        limit: Max results (up to 100 when searching)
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


@mcp.tool(annotations=MUTATING)
@wrap_mcp_error_envelope
@report_exceptions
async def add_facts(
    facts: Annotated[list[SkipValidation[FactInput]], Field(min_length=1)],
) -> dict:
    """
    Add one or more facts.

    Rows are checked one by one, and each valid one is stored even if others are
    not. "results" gives the ID of each new or already existing fact, and "errors"
    says why a row was rejected. The call fails only if no row is valid.

    Args:
        facts: Facts to add
    """
    # FactInput only declares the rows. The operation checks them as they were sent.
    return await _ops.add_facts_batch(cast(list[Any], facts), deps=_deps())


@mcp.tool(annotations=DESTRUCTIVE)
@wrap_mcp_error_envelope
@report_exceptions
async def edit_fact(
    fact_id: str,
    context: str | None = None,
    confidence: Confidence | None = None,
    valid_from: str | None = None,
    valid_to: str | None = None,
) -> dict:
    """
    Change the supplied fields of a fact.

    Subject, predicate and object cannot change. Delete the fact and add a new one instead.

    Args:
        fact_id: Fact UUID
        context: Description of the circumstances ("" clears)
        confidence: Confidence
        valid_from: Start date, YYYY-MM-DD ("" clears)
        valid_to: End date, YYYY-MM-DD ("" clears)
    """
    return await _ops.update_fact(
        fact_id=fact_id,
        context=context,
        confidence=confidence,
        valid_from=valid_from,
        valid_to=valid_to,
        deps=_deps(),
    )


@mcp.tool(annotations=DESTRUCTIVE)
@wrap_mcp_error_envelope
@report_exceptions
async def delete_fact(fact_id: str) -> dict:
    """
    Delete a fact permanently.

    Args:
        fact_id: Fact UUID
    """
    return await _ops.delete_fact(fact_id=fact_id, deps=_deps())


@mcp.tool(annotations=READ_ONLY)
@wrap_mcp_error_envelope
@report_exceptions
async def verify_facts(
    fact_id: str | None = None,
    status: Literal["deleted", "modified", "all"] = "all",
    limit: Limit = 50,
) -> dict:
    """
    Find facts whose source was deleted or modified, or check the sources of one fact.

    Args:
        fact_id: Only count the sources of this fact by status. Use it alone
        status: Which stale sources to look for
        limit: Max facts
    """
    return await _integrity.verify_facts(fact_id=fact_id, status=status, limit=limit, deps=_deps())


@mcp.tool(annotations=MUTATING)
@wrap_mcp_error_envelope
@report_exceptions
async def revalidate_sources(
    fact_id: str | None = None,
    source_id: str | None = None,
    source_type: SourceKind | None = None,
) -> dict:
    """
    Mark sources as current again after checking that the facts still hold.

    Args:
        fact_id: Mark all sources of this fact. Use it alone
        source_id: Mark this note or glossary entry in every fact that cites it
        source_type: Mark every source of this type, or narrow source_id
    """
    return await _integrity.revalidate_fact_sources(
        fact_id=fact_id, source_id=source_id, source_type=source_type, deps=_deps()
    )
