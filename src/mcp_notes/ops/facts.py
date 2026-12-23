"""Fact graph operations.

Operations:
- add_fact: Add a new fact (subject-predicate-object triple)
- add_facts_batch: Batch import multiple facts
- update_fact: Update an existing fact's metadata
- delete_fact: Delete a fact
- query_facts: Query facts by various criteria
- get_entity: Get all facts involving an entity
- list_facts: List facts as summaries
- search_facts: Semantic search across indexed facts
- find_connections: Find connections between entities
- get_neighbors: Get immediate neighbors of an entity
- find_facts: Select one of the read operations above from its arguments
"""

import logging
from collections.abc import Iterable
from datetime import date
from typing import Any
from uuid import UUID

from vector_core import UNSET, UnsetType, is_set, validate_limit
from vector_core.errors import ErrorCode, error_response

from mcp_notes.facts import (
    DuplicateFactError,
    FactNotFoundError,
    FactSource,
    FactStore,
    SourceType,
)
from mcp_notes.ops._deps import DEFAULT_DEPS, Deps
from mcp_notes.ops._mutation import collection_mutation, prepare_collection_mutation

logger = logging.getLogger(__name__)


def _preflight_update_dates(
    store: FactStore,
    fact_id: UUID,
    valid_from: date | None | UnsetType,
    valid_to: date | None | UnsetType,
) -> None:
    """Reject an invalid effective range before embedding or collection access."""
    if not is_set(valid_from) and not is_set(valid_to):
        return
    existing = store.read(fact_id)
    error = _validate_date_range(
        valid_from if is_set(valid_from) else existing.valid_from,
        valid_to if is_set(valid_to) else existing.valid_to,
    )
    if error:
        raise ValueError(error)


# Input validation limits (DoS protection)
MAX_ENTITY_NAME_LENGTH = 1000  # Maximum characters in entity name


def _validate_entity_name(name: str, field: str = "entity") -> str | dict:
    """
    Validate entity name for security/DoS protection.

    Args:
        name: Entity name to validate
        field: Field name for error message

    Returns:
        Validated name (stripped) or error dict
    """
    if not isinstance(name, str):
        # Batch facts come in as list[dict], whose values are not type-coerced
        # by the tool schema, so guard before calling string methods.
        return error_response(ErrorCode.INVALID_INPUT, f"{field} must be a string")
    if not name or not name.strip():
        return error_response(ErrorCode.INVALID_INPUT, f"{field} cannot be empty")
    if len(name) > MAX_ENTITY_NAME_LENGTH:
        return error_response(
            ErrorCode.INVALID_INPUT,
            f"{field} exceeds maximum length of {MAX_ENTITY_NAME_LENGTH} characters",
        )
    return name.strip()


def _validate_confidence(confidence: object) -> str | None:
    """Validate a confidence value against the documented 0.0-1.0 range.

    Returns an error message if ``confidence`` is not a number in that range,
    else ``None``. ``None`` is treated as invalid ("not a number") because the
    stored column is NOT NULL and ``add``/``batch`` always set a value; the one
    caller for which an omitted confidence is legitimate (``update_fact``, where
    it means "leave unchanged") must guard with ``is not None`` before calling.
    """
    if isinstance(confidence, bool) or not isinstance(confidence, int | float):
        return f"confidence must be a number between 0.0 and 1.0, got {confidence!r}"
    if not 0.0 <= confidence <= 1.0:
        return f"confidence must be between 0.0 and 1.0, got {confidence}"
    return None


def _validate_date_range(valid_from: date | None, valid_to: date | None) -> str | None:
    """Validate that a validity interval is not inverted.

    Returns an error message if both bounds are set and ``valid_from`` is after
    ``valid_to`` (which vector-core's FactStore rejects with a ValueError), else
    ``None``. Preflighting here gives a structured error and keeps a bad item in
    a batch from aborting the rest.
    """
    if valid_from is not None and valid_to is not None and valid_from > valid_to:
        return (
            f"valid_from ({valid_from.isoformat()}) must not be after "
            f"valid_to ({valid_to.isoformat()})"
        )
    return None


def _parse_optional_iso_date(value: object, field: str) -> tuple[date | None, str | None]:
    """Parse an optional ISO date (YYYY-MM-DD) from a tool argument.

    Returns ``(parsed_date, None)`` on success, ``(None, None)`` when the field
    is omitted or an empty string (it is optional), and ``(None, error_message)``
    otherwise.

    Only ``None`` (an omitted key) and an empty/whitespace string count as
    absent. A present non-string value such as a JSON ``0`` or ``false`` is
    rejected, not silently dropped: batch facts arrive as ``list[dict]`` whose
    values are not type-coerced by the tool schema, so without this the value
    would either be passed to ``date.fromisoformat`` (which raises an uncaught
    ``TypeError`` on a non-string, aborting the whole batch after earlier facts
    were committed) or, for a falsy non-string, be treated as absent and the
    date silently lost. add_fact's own params are typed ``str | None`` and never
    hit the non-string path, but share this helper so date parsing lives in one
    place.
    """
    if value is None:
        return None, None
    if not isinstance(value, str):
        return None, f"Invalid {field} date format: {value!r}. Use YYYY-MM-DD"
    if not value.strip():
        return None, None
    try:
        return date.fromisoformat(value), None
    except ValueError:
        return None, f"Invalid {field} date format: {value}. Use YYYY-MM-DD"


@collection_mutation
async def add_fact(  # noqa: PLR0911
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
    # Validate entity names and types
    for field, value in [
        ("subject", subject),
        ("predicate", predicate),
        ("object", object),
        ("subject_type", subject_type),
        ("object_type", object_type),
    ]:
        validated = _validate_entity_name(value, field)
        if isinstance(validated, dict):
            return validated  # Error response

    confidence_error = _validate_confidence(confidence)
    if confidence_error:
        return error_response(ErrorCode.INVALID_INPUT, confidence_error)

    store = deps.get_fact_store()

    # Parse dates
    parsed_valid_from, date_error = _parse_optional_iso_date(valid_from, "valid_from")
    if date_error:
        return error_response(ErrorCode.INVALID_INPUT, date_error)
    parsed_valid_to, date_error = _parse_optional_iso_date(valid_to, "valid_to")
    if date_error:
        return error_response(ErrorCode.INVALID_INPUT, date_error)

    range_error = _validate_date_range(parsed_valid_from, parsed_valid_to)
    if range_error:
        return error_response(ErrorCode.INVALID_INPUT, range_error)

    # Build source if provided
    source = None
    if source_type:
        try:
            src_type = SourceType(source_type)
        except ValueError:
            return error_response(
                ErrorCode.INVALID_INPUT,
                f"Invalid source_type: {source_type}. "
                "Must be one of: note, document, glossary, manual",
            )

        try:
            source_id_uuid = UUID(source_id) if source_id else None
        except ValueError:
            return error_response(ErrorCode.INVALID_INPUT, f"Invalid source_id UUID: {source_id}")

        source = FactSource(
            source_type=src_type,
            source_id=source_id_uuid,
            source_path=source_path,
            content_hash=source_hash,
            location=source_location,
        )

    try:
        await prepare_collection_mutation(deps.mutation_indexer)
        fact = store.create(
            subject=subject,
            predicate=predicate,
            object_value=object,
            subject_type=subject_type,
            object_type=object_type,
            context=context,
            confidence=confidence,
            valid_from=parsed_valid_from,
            valid_to=parsed_valid_to,
            source=source,
        )
        # Best-effort because the fact is already committed to the store.
        try:
            indexer = await deps.get_fact_indexer()
            await indexer.index_fact(fact)
        except Exception as e:
            logger.warning(f"Failed to index fact {fact.id}: {e}")
        return fact.to_dict()

    except DuplicateFactError as e:
        return error_response(
            ErrorCode.DUPLICATE,
            f"Fact already exists with same subject/predicate/object (id={e.existing_id})",
        )


# Inherently a long per-item validator (already over the branch limit); the
# added confidence check tips it past the statement limit too. noqa the new
# code rather than carve up well-tested batch logic for a small fix.
@collection_mutation
async def add_facts_batch(facts: list[dict], *, deps: Deps = DEFAULT_DEPS) -> dict:  # noqa: PLR0912, PLR0915
    """Add multiple facts, committing each newly created fact independently."""
    store = deps.get_fact_store()

    added = 0
    duplicates = 0
    errors: list[dict] = []

    for i, fact_data in enumerate(facts):
        # Validate required fields
        if not all(k in fact_data for k in ("subject", "predicate", "object")):
            errors.append(
                {
                    "index": i,
                    "error": "Missing required field(s): subject, predicate, object",
                }
            )
            continue

        # Validate entity names and types (effective values, so explicit blanks
        # are rejected while the always-valid default "entity" passes)
        subject_type = fact_data.get("subject_type", "entity")
        object_type = fact_data.get("object_type", "entity")
        validation_failed = False
        for field, value in (
            ("subject", fact_data["subject"]),
            ("predicate", fact_data["predicate"]),
            ("object", fact_data["object"]),
            ("subject_type", subject_type),
            ("object_type", object_type),
        ):
            validated = _validate_entity_name(value, field)
            if isinstance(validated, dict):
                errors.append({"index": i, "error": validated.get("error", f"Invalid {field}")})
                validation_failed = True
                break
        if validation_failed:
            continue

        confidence = fact_data.get("confidence", 1.0)
        confidence_error = _validate_confidence(confidence)
        if confidence_error:
            errors.append({"index": i, "error": confidence_error})
            continue

        # Parse dates. Batch dict values are not type-coerced by the tool
        # schema, so a non-string valid_from/valid_to must be rejected as a
        # per-item error rather than crashing the whole batch on a TypeError.
        parsed_valid_from, date_error = _parse_optional_iso_date(
            fact_data.get("valid_from"), "valid_from"
        )
        if date_error:
            errors.append({"index": i, "error": date_error})
            continue
        parsed_valid_to, date_error = _parse_optional_iso_date(
            fact_data.get("valid_to"), "valid_to"
        )
        if date_error:
            errors.append({"index": i, "error": date_error})
            continue

        range_error = _validate_date_range(parsed_valid_from, parsed_valid_to)
        if range_error:
            errors.append({"index": i, "error": range_error})
            continue

        # Build source if provided
        source = None
        if fact_data.get("source_type"):
            try:
                src_type = SourceType(fact_data["source_type"])
            except ValueError:
                errors.append(
                    {
                        "index": i,
                        "error": f"Invalid source_type: {fact_data['source_type']}",
                    }
                )
                continue

            try:
                source_id_uuid = (
                    UUID(fact_data["source_id"]) if fact_data.get("source_id") else None
                )
            except ValueError:
                errors.append(
                    {
                        "index": i,
                        "error": f"Invalid source_id UUID: {fact_data['source_id']}",
                    }
                )
                continue

            source = FactSource(
                source_type=src_type,
                source_id=source_id_uuid,
                source_path=fact_data.get("source_path"),
                content_hash=fact_data.get("source_hash"),
                location=fact_data.get("source_location"),
            )

        try:
            await prepare_collection_mutation(deps.mutation_indexer)
            store.create(
                subject=fact_data["subject"],
                predicate=fact_data["predicate"],
                object_value=fact_data["object"],
                subject_type=subject_type,
                object_type=object_type,
                context=fact_data.get("context"),
                confidence=confidence,
                valid_from=parsed_valid_from,
                valid_to=parsed_valid_to,
                source=source,
            )
            added += 1

        except DuplicateFactError:
            duplicates += 1

    if added:
        # One incremental pass avoids invoking the indexer separately for every
        # created fact.
        try:
            indexer = await deps.get_fact_indexer()
            await indexer.index_all(force=False)
        except Exception as e:
            logger.warning(f"Failed to index {added} added facts: {e}")

    return {
        "added": added,
        "duplicates": duplicates,
        "errors": errors,
        "total_processed": len(facts),
    }


@collection_mutation
async def update_fact(  # noqa: PLR0911, PLR0912
    fact_id: str,
    context: str | None = None,
    confidence: float | None = None,
    valid_from: str | None = None,
    valid_to: str | None = None,
    *,
    deps: Deps = DEFAULT_DEPS,
) -> dict:
    """Update an existing fact's metadata."""

    store = deps.get_fact_store()

    try:
        uuid = UUID(fact_id)
    except ValueError:
        return error_response(ErrorCode.INVALID_UUID, f"Invalid UUID: {fact_id}")

    # None means "leave unchanged" here, so only validate a supplied value.
    if confidence is not None:
        confidence_error = _validate_confidence(confidence)
        if confidence_error:
            return error_response(ErrorCode.INVALID_INPUT, confidence_error)

    # Parse dates if provided - UNSET means not provided
    parsed_valid_from: date | None | UnsetType = UNSET
    parsed_valid_to: date | None | UnsetType = UNSET

    if valid_from is not None:
        if valid_from == "":
            parsed_valid_from = None  # Clear
        else:
            try:
                parsed_valid_from = date.fromisoformat(valid_from)
            except ValueError:
                return error_response(
                    ErrorCode.INVALID_INPUT,
                    f"Invalid valid_from date format: {valid_from}. Use YYYY-MM-DD",
                )

    if valid_to is not None:
        if valid_to == "":
            parsed_valid_to = None  # Clear
        else:
            try:
                parsed_valid_to = date.fromisoformat(valid_to)
            except ValueError:
                return error_response(
                    ErrorCode.INVALID_INPUT,
                    f"Invalid valid_to date format: {valid_to}. Use YYYY-MM-DD",
                )

    try:
        # Use UNSET as sentinel for "not provided" - update() handles this
        _preflight_update_dates(store, uuid, parsed_valid_from, parsed_valid_to)
        await prepare_collection_mutation(deps.mutation_indexer)
        fact = store.update(
            fact_id=uuid,
            context=context if context is not None else UNSET,
            confidence=confidence,
            valid_from=parsed_valid_from,
            valid_to=parsed_valid_to,
        )
        # Re-index so the semantic search payload reflects the update. index_fact
        # is atomic (it upserts the stable-id point in place, vector-core
        # >= 1.2.11), so a transient failure leaves the previous point intact.
        # Best-effort, as with delete_fact.
        try:
            indexer = await deps.get_fact_indexer()
            await indexer.index_fact(fact)
        except Exception as e:
            logger.warning(f"Failed to re-index fact {uuid}: {e}")
        return fact.to_dict()

    except FactNotFoundError:
        return error_response(ErrorCode.FACT_NOT_FOUND, f"Fact not found: {fact_id}")
    except ValueError as e:
        # e.g. the resulting valid_from/valid_to range is inverted. update()
        # validates the effective range (existing value where not provided), so
        # this is caught here rather than preflighted at the tool layer.
        return error_response(ErrorCode.INVALID_INPUT, str(e))


@collection_mutation
async def delete_fact(fact_id: str, *, deps: Deps = DEFAULT_DEPS) -> dict:
    """Delete a fact and its sources."""
    store = deps.get_fact_store()

    try:
        uuid = UUID(fact_id)
    except ValueError:
        return error_response(ErrorCode.INVALID_UUID, f"Invalid UUID: {fact_id}")

    await prepare_collection_mutation(deps.mutation_indexer)
    deleted = store.delete(uuid)
    if deleted:
        # Remove the fact's point from the semantic index too: search_facts reads
        # straight from the index payload with no store existence check, so a
        # stale point would keep returning the deleted fact. Best-effort -- index
        # unavailability must not fail the delete (mirrors NoteService delete).
        try:
            indexer = await deps.get_fact_indexer()
            await indexer.delete_fact_index(uuid)
        except Exception as e:
            logger.warning(f"Failed to delete fact index for {uuid}: {e}")
        return {"success": True, "deleted_id": fact_id}
    else:
        return error_response(ErrorCode.FACT_NOT_FOUND, f"Fact not found: {fact_id}")


async def query_facts(
    subject: str | None = None,
    predicate: str | None = None,
    object: str | None = None,
    subject_type: str | None = None,
    object_type: str | None = None,
    min_confidence: float | None = None,
    valid_at: str | None = None,
    limit: int = 50,
    *,
    deps: Deps = DEFAULT_DEPS,
) -> list[dict]:
    """Query facts by various criteria."""

    store = deps.get_fact_store()

    # Parse valid_at date
    parsed_valid_at = None
    if valid_at:
        try:
            parsed_valid_at = date.fromisoformat(valid_at)
        except ValueError:
            return [
                error_response(
                    ErrorCode.INVALID_INPUT,
                    f"Invalid valid_at date format: {valid_at}. Use YYYY-MM-DD",
                )
            ]

    limit = validate_limit(limit, 50)

    facts = store.query(
        subject=subject,
        predicate=predicate,
        object_value=object,
        subject_type=subject_type,
        object_type=object_type,
        min_confidence=min_confidence,
        valid_at=parsed_valid_at,
        limit=limit,
    )

    return [f.to_dict() for f in facts]


async def get_entity(
    name: str, entity_type: str | None = None, *, deps: Deps = DEFAULT_DEPS
) -> dict:
    """Get all facts involving an entity (as subject or object)."""
    # Validate entity name
    validated = _validate_entity_name(name, "name")
    if isinstance(validated, dict):
        return validated  # Error response
    name = validated

    store = deps.get_fact_store()

    facts = store.get_entity_facts(name, entity_type)

    # Categorize facts
    as_subject = []
    as_object = []
    for fact in facts:
        if fact.subject.lower() == name.lower():
            as_subject.append(fact.to_dict())
        if fact.object_value.lower() == name.lower():
            as_object.append(fact.to_dict())

    return {
        "entity": name,
        "entity_type": entity_type,
        "as_subject": as_subject,
        "as_object": as_object,
        "total_facts": len(facts),
    }


async def list_facts(
    limit: int = 50,
    subject_type: str | None = None,
    object_type: str | None = None,
    predicate: str | None = None,
    *,
    deps: Deps = DEFAULT_DEPS,
) -> list[dict]:
    """List facts as lightweight summaries."""
    store = deps.get_fact_store()

    limit = validate_limit(limit, 50)

    summaries = store.list_summaries(
        subject_type=subject_type,
        object_type=object_type,
        predicate=predicate,
        limit=limit,
    )

    return [s.to_dict() for s in summaries]


async def search_facts(
    query: str,
    limit: int = 10,
    *,
    deps: Deps = DEFAULT_DEPS,
) -> list[dict]:
    """Semantic search across indexed facts."""
    limit = validate_limit(limit, 10, maximum=100)

    # Use search engine with type_filter="fact"
    engine = await deps.get_search()
    results = await engine.search(
        query=query,
        type_filter="fact",
        limit=limit,
    )

    # Convert SearchResult to fact-friendly format
    output = []
    for r in results:
        output.append(
            {
                "fact_id": str(r.note.id),
                "title": r.note.title,
                "excerpt": r.note.excerpt,
                "score": r.score,
                "types": r.note.tags,  # subject_type and object_type
                "highlights": r.highlights,
            }
        )

    return output


async def find_connections(
    source_entity: str,
    target_entity: str | None = None,
    source_type: str | None = None,
    target_type: str | None = None,
    max_depth: int = 3,
    limit: int = 10,
    *,
    deps: Deps = DEFAULT_DEPS,
) -> list[dict]:
    """Find connections between entities using BFS graph traversal."""
    # Validate entity names
    validated_source = _validate_entity_name(source_entity, "source_entity")
    if isinstance(validated_source, dict):
        return [validated_source]  # Error response
    source_entity = validated_source

    if target_entity is not None:
        validated_target = _validate_entity_name(target_entity, "target_entity")
        if isinstance(validated_target, dict):
            return [validated_target]  # Error response
        target_entity = validated_target

    store = deps.get_fact_store()

    max_depth = max(1, min(10, max_depth))
    limit = validate_limit(limit, 10)

    paths = store.find_connections(
        source_entity=source_entity,
        target_entity=target_entity,
        source_type=source_type,
        target_type=target_type,
        max_depth=max_depth,
        limit=limit,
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

    return result


async def get_neighbors(
    entity: str,
    entity_type: str | None = None,
    *,
    deps: Deps = DEFAULT_DEPS,
) -> list[dict]:
    """Get immediate neighbors of an entity in the fact graph."""
    # Validate entity name
    validated = _validate_entity_name(entity, "entity")
    if isinstance(validated, dict):
        return [validated]  # Error response
    entity = validated

    store = deps.get_fact_store()
    return store.get_neighbors(entity=entity, entity_type=entity_type)


async def find_facts(  # noqa: PLR0911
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
    *,
    deps: Deps = DEFAULT_DEPS,
) -> list[dict] | dict:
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
    selected = [name for name, value in modes.items() if value is not None]
    supplied = {name: value for name, value in filters.items() if value is not None}
    error = _validate_fact_mode(selected, supplied, connect_to)
    if error is None and query is not None and not query.strip():
        error = "query cannot be empty"
    if error:
        return error_response(ErrorCode.INVALID_INPUT, error)

    if query is not None:
        return await search_facts(query=query, limit=limit, deps=deps)
    if entity is not None:
        return await get_entity(name=entity, entity_type=subject_type, deps=deps)
    if neighbors_of is not None:
        return await get_neighbors(entity=neighbors_of, entity_type=subject_type, deps=deps)
    if connect_from is not None:
        return await find_connections(
            source_entity=connect_from,
            target_entity=connect_to,
            source_type=subject_type,
            target_type=object_type,
            max_depth=max_depth,
            limit=limit,
            deps=deps,
        )
    if supplied:
        return await query_facts(**supplied, limit=limit, deps=deps)
    return await list_facts(limit=limit, deps=deps)


def _validate_fact_mode(
    selected: list[str], supplied: Iterable[str], connect_to: str | None
) -> str | None:
    """Return an error message if the arguments mix incompatible lookups."""
    if len(selected) > 1:
        return f"{' and '.join(selected)} cannot be combined"
    if connect_to is not None and selected != ["connect_from"]:
        return "connect_to requires connect_from"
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
