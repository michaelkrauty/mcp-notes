"""Fact graph operations.

Operations:
- add_fact: Add a new fact (subject-predicate-object triple)
- add_facts_batch: Add multiple facts
- update_fact: Update an existing fact's metadata
- delete_fact: Delete a fact
- find_facts: Search, filter, list or traverse facts, using one of:
  - search_facts: Semantic search across indexed facts
  - query_facts: Query or list facts by various criteria
  - get_entity: Get all facts involving an entity
  - get_neighbors: Get immediate neighbors of an entity
  - find_connections: Find connections between entities
"""

import logging
from collections.abc import Iterable, Mapping
from datetime import date
from functools import partial
from typing import TYPE_CHECKING, Any
from uuid import UUID

from vector_core import UNSET, UnsetType, is_set, validate_limit
from vector_core.cli_utils import make_list_envelope
from vector_core.errors import ErrorCode, error_response

from mcp_notes.facts import DuplicateFactError, FactNotFoundError, FactSource, SourceType
from mcp_notes.ops._deps import DEFAULT_DEPS, Deps
from mcp_notes.ops._mutation import collection_mutation, prepare_collection_mutation
from mcp_notes.ops.errors import is_outage
from mcp_notes.ops.search import search_records
from mcp_notes.settings import settings
from mcp_notes.storage.fileops import NoteTooLargeError
from mcp_notes.storage.filesystem import NoteNotFoundError, PathTraversalError

if TYPE_CHECKING:
    from mcp_notes.facts import Fact, FactStore

logger = logging.getLogger(__name__)


def _preflight_update_dates(
    store: "FactStore",
    fact_id: UUID,
    valid_from: date | None | UnsetType,
    valid_to: date | None | UnsetType,
) -> None:
    """Reject an invalid effective range before embedding or collection access."""
    if not is_set(valid_from) and not is_set(valid_to):
        return
    existing = store.read(fact_id)
    _check_date_range(
        valid_from if is_set(valid_from) else existing.valid_from,
        valid_to if is_set(valid_to) else existing.valid_to,
    )


# Input validation limits (DoS protection)
MAX_ENTITY_NAME_LENGTH = 1000  # Maximum characters in entity name

# The fields of one fact, as add_fact and the rows of add_facts_batch take them
_FACT_FIELDS = frozenset(
    "subject predicate object subject_type object_type context confidence valid_from valid_to "
    "source_type source_id source_path source_hash source_location".split()
)


def _check_text(value: object, field: str) -> str:
    """Return the text of an entity name, type or predicate, or raise ValueError."""
    if not isinstance(value, str):
        # Batch facts come in as dicts, whose values are not type-coerced
        # by the tool schema, so guard before calling string methods.
        raise ValueError(f"{field} must be a string")
    if not value.strip():
        raise ValueError(f"{field} cannot be empty")
    if len(value) > MAX_ENTITY_NAME_LENGTH:
        raise ValueError(f"{field} exceeds maximum length of {MAX_ENTITY_NAME_LENGTH} characters")
    return value.strip()


def _check_confidence(confidence: object, field: str = "confidence") -> float:
    """Return a number in the documented 0.0-1.0 range, or raise ValueError.

    None is not a number: the stored column is NOT NULL. A caller for which an
    omitted confidence is legitimate must check for that before calling.
    """
    if isinstance(confidence, bool) or not isinstance(confidence, int | float):
        raise ValueError(f"{field} must be a number between 0.0 and 1.0, got {confidence!r}")
    if not 0.0 <= confidence <= 1.0:
        raise ValueError(f"{field} must be between 0.0 and 1.0, got {confidence}")
    return confidence


def _check_date_range(valid_from: date | None, valid_to: date | None) -> None:
    """Raise ValueError if a validity interval is inverted."""
    if valid_from is not None and valid_to is not None and valid_from > valid_to:
        raise ValueError(
            f"valid_from ({valid_from.isoformat()}) must not be after "
            f"valid_to ({valid_to.isoformat()})"
        )


def _check_date(value: object, field: str) -> date | None:
    """Parse an optional ISO date (YYYY-MM-DD), or raise ValueError.

    Only None (an omitted key) and a blank string count as absent. Any other
    value that is not a string, such as a JSON 0 or false, is rejected rather
    than silently dropped.
    """
    if value is None or (isinstance(value, str) and not value.strip()):
        return None
    try:
        if isinstance(value, str):
            return date.fromisoformat(value)
    except ValueError:
        pass
    raise ValueError(f"Invalid {field} date format: {value}. Use YYYY-MM-DD")


def _check_source(row: Mapping[str, Any], deps: Deps) -> FactSource | None:
    """Build the source of a fact, or raise ValueError."""
    source_type = row.get("source_type")
    if not source_type:
        details = [
            field
            for field in ("source_id", "source_path", "source_hash", "source_location")
            if row.get(field)
        ]
        if details:
            raise ValueError(f"{', '.join(details)} requires source_type")
        return None
    try:
        kind = SourceType(source_type)
    except ValueError:
        raise ValueError(
            f"Invalid source_type: {source_type}. Must be one of: note, document, glossary, manual"
        ) from None
    source_id = row.get("source_id")
    try:
        source_uuid = UUID(source_id) if source_id else None
    except (AttributeError, TypeError, ValueError):
        raise ValueError(f"Invalid source_id UUID: {source_id}") from None
    if kind == SourceType.NOTE and source_uuid:
        store = deps.get_store()
        try:
            store.read(source_uuid)
        except (NoteNotFoundError, PathTraversalError):
            raise ValueError(f"No source note {source_uuid} in {store.notes_dir}") from None
        except (NoteTooLargeError, OSError, ValueError) as e:
            raise ValueError(f"Source note {source_uuid} is not a valid note: {e}") from e
    return FactSource(
        source_type=kind,
        source_id=source_uuid,
        source_path=row.get("source_path"),
        content_hash=row.get("source_hash"),
        location=row.get("source_location"),
    )


def _check_fact(row: Mapping[str, Any], deps: Deps) -> dict[str, Any]:
    """Return the FactStore.create() arguments for one fact, or raise ValueError."""
    if not isinstance(row, Mapping):
        raise ValueError("A fact must be an object")
    if missing := [f for f in ("subject", "predicate", "object") if f not in row]:
        raise ValueError(f"Missing required field(s): {', '.join(missing)}")
    if unknown := sorted(row.keys() - _FACT_FIELDS):
        raise ValueError(f"Unknown field(s): {', '.join(unknown)}")
    for field in ("context", "source_path", "source_hash", "source_location"):
        if not isinstance(row.get(field), str | None):
            raise ValueError(f"{field} must be a string")
    valid_from = _check_date(row.get("valid_from"), "valid_from")
    valid_to = _check_date(row.get("valid_to"), "valid_to")
    _check_date_range(valid_from, valid_to)
    return {
        "subject": _check_text(row["subject"], "subject"),
        "predicate": _check_text(row["predicate"], "predicate"),
        "object_value": _check_text(row["object"], "object"),
        "subject_type": _check_text(row.get("subject_type", "entity"), "subject_type"),
        "object_type": _check_text(row.get("object_type", "entity"), "object_type"),
        "context": row.get("context") or None,
        "confidence": _check_confidence(row.get("confidence", 1.0)),
        "valid_from": valid_from,
        "valid_to": valid_to,
        "source": _check_source(row, deps),
    }


async def index_facts(facts: "list[Fact]", deps: Deps) -> bool:
    """Index facts that are stored already, and return whether that worked for all of them.

    A failure leaves them to the next index pass.
    """
    complete = True
    for position, fact in enumerate(facts):
        try:
            indexer = await deps.get_fact_indexer()
            await indexer.index_fact(fact, retry_timeout=settings.interactive_retry_timeout)
        except Exception as e:
            if is_outage(e):
                logger.warning(f"Failed to index {len(facts) - position} facts: {e}")
                return False
            logger.warning(f"Failed to index fact {fact.id}: {e}")
            complete = False
    return complete


async def _index_new_sources(facts: "list[Fact]", deps: Deps) -> None:
    """Index the cited notes that never were, or a later edit or deletion would go unnoticed."""
    sources = [source for fact in facts for source in fact.sources]
    for note_id in {s.source_id for s in sources if s.source_type == SourceType.NOTE}:
        if note_id is None:
            continue
        try:
            indexer = await deps.mutation_indexer()
            await indexer.index_new_note(note_id, retry_timeout=settings.interactive_retry_timeout)
        except Exception as e:
            logger.warning(f"Failed to index source note {note_id}: {e}")
            if is_outage(e):
                return


@collection_mutation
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
    *,
    deps: Deps = DEFAULT_DEPS,
) -> dict:
    """Add a new fact (subject-predicate-object triple)."""
    try:
        fields = _check_fact(
            {
                "subject": subject,
                "predicate": predicate,
                "object": object,
                "subject_type": subject_type,
                "object_type": object_type,
                "context": context,
                "confidence": confidence,
                "valid_from": valid_from,
                "valid_to": valid_to,
                "source_type": source_type,
                "source_id": source_id,
                "source_path": source_path,
                "source_hash": source_hash,
                "source_location": source_location,
            },
            deps,
        )
    except ValueError as e:
        return error_response(ErrorCode.INVALID_INPUT, str(e))

    await prepare_collection_mutation(deps.mutation_indexer)
    try:
        fact = deps.get_fact_store().create(**fields)
    except DuplicateFactError as e:
        return error_response(
            ErrorCode.DUPLICATE,
            f"Fact already exists with same subject/predicate/object (id={e.existing_id})",
        )
    await index_facts([fact], deps)
    await _index_new_sources([fact], deps)
    return fact.to_dict()


@collection_mutation
async def add_facts_batch(facts: list[dict], *, deps: Deps = DEFAULT_DEPS) -> dict:
    """Add multiple facts, committing each valid one independently.

    ``results`` gives the ID of every row that is stored now, ``errors`` the
    reason for every other row. It is an error if no row is valid.
    """
    if not facts:
        return error_response(ErrorCode.INVALID_INPUT, "Provide at least one fact")
    results: list[dict] = []
    errors: list[dict] = []
    added = []
    for index, row in enumerate(facts):
        try:
            fields = _check_fact(row, deps)
        except ValueError as e:
            errors.append({"index": index, "error": str(e)})
            continue
        await prepare_collection_mutation(deps.mutation_indexer)
        try:
            fact = deps.get_fact_store().create(**fields)
        except DuplicateFactError as e:
            results.append({"index": index, "id": e.existing_id, "status": "duplicate"})
        else:
            results.append({"index": index, "id": str(fact.id), "status": "added"})
            added.append(fact)

    if errors and not results:
        reasons = "; ".join(f"row {e['index']}: {e['error']}" for e in errors)
        return error_response(ErrorCode.INVALID_INPUT, reasons, details={"errors": errors})
    await index_facts(added, deps)
    await _index_new_sources(added, deps)
    return {
        "added": len(added),
        "duplicates": len(results) - len(added),
        "results": results,
        "errors": errors,
    }


@collection_mutation
async def update_fact(
    fact_id: str,
    context: str | None = None,
    confidence: float | None = None,
    valid_from: str | None = None,
    valid_to: str | None = None,
    *,
    deps: Deps = DEFAULT_DEPS,
) -> dict:
    """Update the supplied metadata of a fact. A blank string clears a field."""
    try:
        uuid = UUID(fact_id)
    except ValueError:
        return error_response(ErrorCode.INVALID_UUID, f"Invalid UUID: {fact_id}")
    if all(value is None for value in (context, confidence, valid_from, valid_to)):
        return error_response(
            ErrorCode.INVALID_INPUT,
            "Provide at least one of context, confidence, valid_from or valid_to",
        )

    store = deps.get_fact_store()
    try:
        if confidence is not None:
            _check_confidence(confidence)
        # UNSET means not provided, None means clear
        start = _check_date(valid_from, "valid_from") if valid_from is not None else UNSET
        end = _check_date(valid_to, "valid_to") if valid_to is not None else UNSET
        _preflight_update_dates(store, uuid, start, end)
        await prepare_collection_mutation(deps.mutation_indexer)
        fact = store.update(
            fact_id=uuid,
            context=UNSET if context is None else context.strip() or None,
            confidence=confidence,
            valid_from=start,
            valid_to=end,
        )
    except FactNotFoundError:
        return error_response(ErrorCode.FACT_NOT_FOUND, f"Fact not found: {fact_id}")
    except ValueError as e:
        return error_response(ErrorCode.INVALID_INPUT, str(e))
    # Re-index so that a search finds the new context. The point is replaced in
    # place, so a failure leaves the previous one.
    await index_facts([fact], deps)
    return fact.to_dict()


@collection_mutation
async def delete_fact(fact_id: str, *, deps: Deps = DEFAULT_DEPS) -> dict:
    """Delete a fact and its sources."""
    try:
        uuid = UUID(fact_id)
    except ValueError:
        return error_response(ErrorCode.INVALID_UUID, f"Invalid UUID: {fact_id}")

    await prepare_collection_mutation(deps.mutation_indexer)
    if not deps.get_fact_store().delete(uuid):
        return error_response(ErrorCode.FACT_NOT_FOUND, f"Fact not found: {fact_id}")
    # Remove the fact's point from the semantic index too, or it would take a
    # place among the search results. Best-effort, as index unavailability must
    # not fail the delete (mirrors NoteService delete).
    try:
        indexer = await deps.get_fact_indexer()
        await indexer.delete_fact_index(uuid)
    except Exception as e:
        logger.warning(f"Failed to delete fact index for {uuid}: {e}")
    return {"success": True, "deleted_id": fact_id}


async def query_facts(
    subject: str | None = None,
    predicate: str | None = None,
    object: str | None = None,
    subject_type: str | None = None,
    object_type: str | None = None,
    min_confidence: float | None = None,
    valid_at: str | None = None,
    limit: int = 20,
    *,
    deps: Deps = DEFAULT_DEPS,
) -> dict:
    """Query facts by various criteria, or list the latest without any."""
    try:
        day = _check_date(valid_at, "valid_at")
        if min_confidence is not None:
            _check_confidence(min_confidence, "min_confidence")
    except ValueError as e:
        return error_response(ErrorCode.INVALID_INPUT, str(e))

    facts = deps.get_fact_store().query(
        subject=subject,
        predicate=predicate,
        object_value=object,
        subject_type=subject_type,
        object_type=object_type,
        min_confidence=min_confidence,
        valid_at=day,
        limit=limit + 1,
    )
    return _envelope([fact.to_dict() for fact in facts], limit)


def _envelope(rows: list[dict], limit: int) -> dict:
    return make_list_envelope(rows[:limit], truncated=len(rows) > limit)


async def get_entity(
    name: str, entity_type: str | None = None, limit: int = 20, *, deps: Deps = DEFAULT_DEPS
) -> dict:
    """Get all facts involving an entity (as subject or object), the latest first."""
    try:
        name = _check_text(name, "entity")
    except ValueError as e:
        return error_response(ErrorCode.INVALID_INPUT, str(e))
    facts = deps.get_fact_store().get_entity_facts(name, entity_type)
    facts.sort(key=lambda fact: fact.modified, reverse=True)
    return _envelope([fact.to_dict() for fact in facts], limit)


async def search_facts(query: str, limit: int = 20, *, deps: Deps = DEFAULT_DEPS) -> dict:
    """Semantic search across indexed facts."""
    find = partial((await deps.get_search()).search, query=query, type_filter="fact")
    read = deps.get_fact_store().read
    return await search_records(find, read, FactNotFoundError, min(limit, 100))


async def find_connections(
    source_entity: str,
    target_entity: str | None = None,
    source_type: str | None = None,
    target_type: str | None = None,
    max_depth: int = 3,
    limit: int = 20,
    *,
    deps: Deps = DEFAULT_DEPS,
) -> dict:
    """Find connections between entities using BFS graph traversal."""
    try:
        source_entity = _check_text(source_entity, "connect_from")
        if target_entity is not None:
            target_entity = _check_text(target_entity, "connect_to")
        if not 1 <= max_depth <= 10:
            raise ValueError(f"max_depth must be between 1 and 10, got {max_depth}")
    except ValueError as e:
        return error_response(ErrorCode.INVALID_INPUT, str(e))

    paths = deps.get_fact_store().find_connections(
        source_entity=source_entity,
        target_entity=target_entity,
        source_type=source_type,
        target_type=target_type,
        max_depth=max_depth,
        limit=limit + 1,
    )

    # Convert to serializable format
    result = []
    for path in paths:
        # Rebuild the entity chain direction-aware. The store's BFS is
        # undirected (a fact may be traversed object->subject), so walk the
        # path with a cursor starting at the requested source entity and take
        # the far side of each fact. Comparisons are case-insensitive to match
        # the BFS's LOWER() entity matching.
        entities: list[str] = []
        current = source_entity
        for fact in path:
            if fact.subject.lower() == current.lower():
                near, far = fact.subject, fact.object_value
            else:
                near, far = fact.object_value, fact.subject
            if not entities:
                entities.append(near)
            entities.append(far)
            current = far

        result.append(
            {
                "path": [
                    {
                        "id": str(f.id),
                        "subject": f.subject,
                        "subject_type": f.subject_type,
                        "predicate": f.predicate,
                        "object": f.object_value,
                        "object_type": f.object_type,
                    }
                    for f in path
                ],
                "entities": entities,
                "length": len(path),
            }
        )

    return _envelope(result, limit)


async def get_neighbors(
    entity: str,
    entity_type: str | None = None,
    limit: int = 20,
    *,
    deps: Deps = DEFAULT_DEPS,
) -> dict:
    """Get immediate neighbors of an entity in the fact graph, with the connecting fact's ID."""
    try:
        entity = _check_text(entity, "neighbors_of")
    except ValueError as e:
        return error_response(ErrorCode.INVALID_INPUT, str(e))
    neighbors = deps.get_fact_store().get_neighbors(entity=entity, entity_type=entity_type)
    return _envelope([{"id": row.pop("fact_id"), **row} for row in neighbors], limit)


async def find_facts(  # noqa: PLR0911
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
    min_confidence: float | None = None,
    valid_at: str | None = None,
    limit: int = 20,
    *,
    deps: Deps = DEFAULT_DEPS,
) -> dict:
    """Search, filter, list or traverse facts, depending on the arguments supplied."""
    modes = {
        "query": query,
        "entity": entity,
        "neighbors_of": neighbors_of,
        "connect_from": connect_from,
    }
    filters: dict[str, Any] = {
        "subject": subject,
        "predicate": predicate,
        "object": object,
        "subject_type": subject_type,
        "object_type": object_type,
        "min_confidence": min_confidence,
        "valid_at": valid_at,
    }
    paths = {"connect_to": connect_to, "max_depth": max_depth}
    selected = [name for name, value in modes.items() if value is not None]
    supplied = {name: value for name, value in filters.items() if value is not None}
    path_options = [name for name, value in paths.items() if value is not None]
    error = _validate_fact_mode(selected, supplied, path_options)
    if error is None and query is not None and not query.strip():
        error = "query cannot be empty"
    if error:
        return error_response(ErrorCode.INVALID_INPUT, error)

    limit = validate_limit(limit, 20)
    if query is not None:
        return await search_facts(query=query, limit=limit, deps=deps)
    if entity is not None:
        return await get_entity(name=entity, entity_type=subject_type, limit=limit, deps=deps)
    if neighbors_of is not None:
        return await get_neighbors(
            entity=neighbors_of, entity_type=subject_type, limit=limit, deps=deps
        )
    if connect_from is not None:
        return await find_connections(
            source_entity=connect_from,
            target_entity=connect_to,
            source_type=subject_type,
            target_type=object_type,
            max_depth=3 if max_depth is None else max_depth,
            limit=limit,
            deps=deps,
        )
    return await query_facts(**supplied, limit=limit, deps=deps)


def _validate_fact_mode(
    selected: list[str], supplied: Iterable[str], path_options: list[str]
) -> str | None:
    """Return an error message if the arguments mix incompatible lookups."""
    if len(selected) > 1:
        return f"{' and '.join(selected)} cannot be combined"
    if path_options and selected != ["connect_from"]:
        return f"{' and '.join(path_options)} requires connect_from"
    if not selected:
        return None
    mode = selected[0]
    allowed = {
        "query": (),
        "entity": ("subject_type",),
        "neighbors_of": ("subject_type",),
        "connect_from": ("subject_type", "object_type"),
    }[mode]
    rejected = [name for name in supplied if name not in allowed]
    return f"{mode} cannot be combined with {', '.join(rejected)}" if rejected else None
