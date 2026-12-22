"""Fact graph operations.

Tools:
- add_fact: Add a new fact (subject-predicate-object triple)
- add_facts_batch: Batch import multiple facts
- update_fact: Update an existing fact's metadata
- delete_fact: Delete a fact
- query_facts: Query facts by various criteria
- get_entity: Get all facts involving an entity
- list_facts: List facts as summaries
- search_facts: Semantic search across indexed facts
- index_facts: Index all facts for semantic search
- find_connections: Find connections between entities
- get_neighbors: Get immediate neighbors of an entity
"""

from mcp_notes.app import mcp
from mcp_notes.ops import Deps
from mcp_notes.ops import facts as _ops
from mcp_notes.singletons import get_fact_indexer, get_fact_store, get_search
from mcp_notes.tools import mutation


def _deps() -> Deps:
    # Resolved per call so patches of this module's getters take effect.
    return Deps(
        get_fact_store=get_fact_store,
        get_search=get_search,
        get_fact_indexer=get_fact_indexer,
        mutation_indexer=mutation.get_indexer,
    )


@mcp.tool()
async def add_fact(
    subject: str,
    predicate: str,
    object: str,
    subject_type: str = "entity",
    object_type: str = "entity",
    context: str | None = None,
    confidence: float = 1.0,
    valid_from: str | None = None,
    valid_to: str | None = None,
    source_type: str | None = None,
    source_id: str | None = None,
    source_path: str | None = None,
    source_hash: str | None = None,
    source_location: str | None = None,
) -> dict:
    """
    Add a new fact (subject-predicate-object triple).

    Args:
        subject: Subject entity name (e.g., "John Smith")
        predicate: Relationship type (e.g., "works_at", "served_in")
        object: Object entity name (e.g., "Acme Corp")
        subject_type: Type of subject (e.g., "person", "organization")
        object_type: Type of object (e.g., "organization", "military_unit")
        context: Optional context description (e.g., "as squad leader")
        confidence: Confidence level 0.0-1.0 (1.0 = verified/manual)
        valid_from: Start date of validity (ISO format: YYYY-MM-DD)
        valid_to: End date of validity (ISO format: YYYY-MM-DD)
        source_type: Source type ("note", "document", "glossary", "manual")
        source_id: Source UUID (for notes/glossary)
        source_path: Source path (for documents)
        source_hash: Content hash (for documents)
        source_location: Location within source (e.g., "page 3")

    Returns:
        Created fact as dict
    """
    return await _ops.add_fact(
        subject=subject,
        predicate=predicate,
        object=object,
        subject_type=subject_type,
        object_type=object_type,
        context=context,
        confidence=confidence,
        valid_from=valid_from,
        valid_to=valid_to,
        source_type=source_type,
        source_id=source_id,
        source_path=source_path,
        source_hash=source_hash,
        source_location=source_location,
        deps=_deps(),
    )


@mcp.tool()
async def add_facts_batch(facts: list[dict]) -> dict:
    """
    Add multiple facts, committing each newly created fact independently.

    Args:
        facts: List of fact dicts, each with same fields as add_fact:
            - subject, predicate, object (required)
            - subject_type, object_type, context, confidence, valid_from, valid_to
            - source_type, source_id, source_path, source_hash, source_location

    Returns:
        Summary dict with added count, duplicates count, and any errors
    """
    return await _ops.add_facts_batch(facts=facts, deps=_deps())


@mcp.tool()
async def update_fact(
    fact_id: str,
    context: str | None = None,
    confidence: float | None = None,
    valid_from: str | None = None,
    valid_to: str | None = None,
) -> dict:
    """
    Update an existing fact's metadata.

    Note: Subject, predicate, and object are immutable (delete and recreate if needed).

    Args:
        fact_id: Fact UUID string
        context: New context description (omit or null leaves it unchanged;
            pass an empty string "" to set it blank)
        confidence: New confidence level 0.0-1.0
        valid_from: New start date in ISO format (omit or null leaves it
            unchanged; pass an empty string "" to clear it)
        valid_to: New end date in ISO format (omit or null leaves it
            unchanged; pass an empty string "" to clear it)

    Returns:
        Updated fact as dict
    """
    return await _ops.update_fact(
        fact_id=fact_id,
        context=context,
        confidence=confidence,
        valid_from=valid_from,
        valid_to=valid_to,
        deps=_deps(),
    )


@mcp.tool()
async def delete_fact(fact_id: str) -> dict:
    """
    Delete a fact and its sources.

    Args:
        fact_id: Fact UUID string

    Returns:
        Success status
    """
    return await _ops.delete_fact(fact_id=fact_id, deps=_deps())


@mcp.tool()
async def query_facts(
    subject: str | None = None,
    predicate: str | None = None,
    object: str | None = None,
    subject_type: str | None = None,
    object_type: str | None = None,
    min_confidence: float | None = None,
    valid_at: str | None = None,
    limit: int = 50,
) -> list[dict]:
    """
    Query facts by various criteria.

    Args:
        subject: Filter by subject (case-insensitive)
        predicate: Filter by predicate (case-insensitive)
        object: Filter by object (case-insensitive)
        subject_type: Filter by subject type
        object_type: Filter by object type
        min_confidence: Minimum confidence threshold
        valid_at: Filter by validity date (ISO format: YYYY-MM-DD)
        limit: Maximum results (1-100, default 50)

    Returns:
        List of matching facts
    """
    return await _ops.query_facts(
        subject=subject,
        predicate=predicate,
        object=object,
        subject_type=subject_type,
        object_type=object_type,
        min_confidence=min_confidence,
        valid_at=valid_at,
        limit=limit,
        deps=_deps(),
    )


@mcp.tool()
async def get_entity(name: str, entity_type: str | None = None) -> dict:
    """
    Get all facts involving an entity (as subject or object).

    Args:
        name: Entity name (case-insensitive)
        entity_type: Optional entity type filter

    Returns:
        Dict with entity info and related facts
    """
    return await _ops.get_entity(name=name, entity_type=entity_type, deps=_deps())


@mcp.tool()
async def list_facts(
    limit: int = 50,
    subject_type: str | None = None,
    object_type: str | None = None,
    predicate: str | None = None,
) -> list[dict]:
    """
    List facts as lightweight summaries.

    Args:
        limit: Maximum results (1-100, default 50)
        subject_type: Filter by subject type
        object_type: Filter by object type
        predicate: Filter by predicate

    Returns:
        List of fact summaries
    """
    return await _ops.list_facts(
        limit=limit,
        subject_type=subject_type,
        object_type=object_type,
        predicate=predicate,
        deps=_deps(),
    )


@mcp.tool()
async def search_facts(
    query: str,
    limit: int = 10,
) -> list[dict]:
    """
    Semantic search across indexed facts.

    Args:
        query: Natural language search query
        limit: Maximum results (1-100, default 10)

    Returns:
        List of matching facts with scores
    """
    return await _ops.search_facts(query=query, limit=limit, deps=_deps())


@mcp.tool()
async def index_facts(
    force: bool = False,
) -> dict:
    """
    Index all facts for semantic search.

    Args:
        force: If True, reindex all facts. If False, only index new facts.

    Returns:
        Indexing result with counts
    """
    return await _ops.index_facts(force=force, deps=_deps())


@mcp.tool()
async def find_connections(
    source_entity: str,
    target_entity: str | None = None,
    source_type: str | None = None,
    target_type: str | None = None,
    max_depth: int = 3,
    limit: int = 10,
) -> list[dict]:
    """
    Find connections between entities using BFS graph traversal.

    Discovers how entities are related through chains of facts.

    Args:
        source_entity: Starting entity name
        target_entity: Target entity to find path to (optional)
                      If None, returns all reachable entities up to max_depth
        source_type: Type of source entity (optional, for disambiguation)
        target_type: Type of target entity (optional, for disambiguation)
        max_depth: Maximum path length (1-10, default 3)
        limit: Maximum paths to return (1-100, default 10)

    Returns:
        List of connection paths, each containing:
        - path: List of facts connecting the entities
        - entities: List of entity names in the path
    """
    return await _ops.find_connections(
        source_entity=source_entity,
        target_entity=target_entity,
        source_type=source_type,
        target_type=target_type,
        max_depth=max_depth,
        limit=limit,
        deps=_deps(),
    )


@mcp.tool()
async def get_neighbors(
    entity: str,
    entity_type: str | None = None,
) -> list[dict]:
    """
    Get immediate neighbors of an entity in the fact graph.

    Returns all entities directly connected by a single fact.

    Args:
        entity: Entity name to get neighbors for
        entity_type: Type filter (optional, for disambiguation)

    Returns:
        List of neighbors with:
        - entity: Neighbor entity name
        - type: Neighbor entity type
        - predicate: Relationship predicate
        - direction: 'outgoing' (entity is subject) or 'incoming' (entity is object)
        - fact_id: UUID of connecting fact
    """
    return await _ops.get_neighbors(entity=entity, entity_type=entity_type, deps=_deps())
