"""Glossary management operations.

Operations:
- add_glossary_entry: Add a new glossary entry
- lookup_term: Exact lookup by term or alias
- search_glossary: Semantic search for glossary entries
- list_glossary: List all glossary entries
- update_glossary_entry: Update an existing entry
- delete_glossary_entry: Delete an entry
- query_glossary: Look up, search or list, depending on the arguments
- set_glossary_entry: Update an entry, or create it if it does not exist
"""

import logging
from functools import partial
from uuid import UUID

from vector_core import UNSET, UnsetType, is_set, validate_limit
from vector_core.cli_utils import make_list_envelope
from vector_core.errors import ErrorCode, error_response
from vector_core.glossary import GlossaryNotFoundError, TermExistsError

from mcp_notes.ops._deps import DEFAULT_DEPS, Deps
from mcp_notes.ops._mutation import collection_mutation, prepare_collection_mutation
from mcp_notes.ops.search import search_records
from mcp_notes.settings import settings

logger = logging.getLogger(__name__)


def _require_text(value: str, field: str) -> dict | None:
    """Return an INVALID_INPUT error dict if a text field is blank, else None.

    These tools call the GlossaryStore directly (not through vector-core's
    GlossaryToolHelper), so the store-facing validation has to live here.
    """
    if not isinstance(value, str) or not value.strip():
        return error_response(ErrorCode.INVALID_INPUT, f"{field} must be a non-empty string")
    return None


def _require_alias_texts(aliases: list[str]) -> dict | None:
    """Return an INVALID_INPUT error dict if any alias is blank or a duplicate
    after normalization (strip + case-fold), else None.

    Duplicates must be caught before the store touches the database: alias
    replacement deletes the old aliases first, so a UNIQUE-constraint failure
    mid-insert would leave the entry partially mutated.
    """
    seen: set[str] = set()
    for alias in aliases:
        if not isinstance(alias, str) or not alias.strip():
            return error_response(ErrorCode.INVALID_INPUT, "aliases must not contain empty strings")
        normalized = alias.strip().lower()
        if normalized in seen:
            return error_response(ErrorCode.INVALID_INPUT, f"duplicate alias: {alias.strip()}")
        seen.add(normalized)
    return None


def _validate_update_inputs(
    term: str | None,
    expansion: str | None,
    definition: str | None,
    domain: str | None | UnsetType,
    aliases: list[str] | None | UnsetType,
) -> dict | None:
    """Validate update_glossary_entry inputs; return an error dict or None.

    None means "leave unchanged" for term/expansion/definition, so only
    explicit values are checked; aliases use UNSET for "unchanged" and
    None/[] for "clear", which are valid and stay untouched.
    """
    fields = ((term, "term"), (expansion, "expansion"), (definition, "definition"))
    if all(value is None for value, _ in fields) and not (is_set(domain) or is_set(aliases)):
        return error_response(ErrorCode.INVALID_INPUT, "Provide at least one field to change")
    for value, field in fields:
        if value is not None:
            err = _require_text(value, field)
            if err:
                return err
    if is_set(aliases) and aliases is not None:
        return _require_alias_texts(aliases)
    return None


@collection_mutation
async def add_glossary_entry(
    term: str,
    expansion: str,
    definition: str,
    domain: str | None = None,
    aliases: list[str] | None = None,
    *,
    deps: Deps = DEFAULT_DEPS,
) -> dict:
    """Add a new glossary entry."""
    for value, field in ((term, "term"), (expansion, "expansion"), (definition, "definition")):
        err = _require_text(value, field)
        if err:
            return err
    if aliases is not None:
        err = _require_alias_texts(aliases)
        if err:
            return err

    term = term.strip()
    expansion = expansion.strip()
    definition = definition.strip()
    # A blank domain means "no domain", matching update_glossary_entry's
    # documented "" semantics.
    domain = domain.strip() if isinstance(domain, str) and domain.strip() else None
    aliases = [a.strip() for a in aliases] if aliases is not None else None

    store = deps.get_glossary_store()

    try:
        await prepare_collection_mutation(deps.mutation_indexer)
        entry = store.create(
            term=term,
            expansion=expansion,
            definition=definition,
            domain=domain,
            aliases=aliases,
        )

        # Index for search
        try:
            indexer = await deps.get_glossary_indexer()
            await indexer.index_entry(entry.id, retry_timeout=settings.interactive_retry_timeout)
        except Exception as e:
            logger.warning(f"Failed to index glossary entry: {e}")

        return entry.to_dict()

    except TermExistsError as e:
        return error_response(ErrorCode.DUPLICATE, f"Term '{e.term}' already exists")


async def lookup_term(term: str, *, deps: Deps = DEFAULT_DEPS) -> dict:
    """Exact lookup by term or alias (case-insensitive)."""
    store = deps.get_glossary_store()
    entry = store.lookup(term)

    if entry:
        return entry.to_dict()
    return error_response(ErrorCode.GLOSSARY_NOT_FOUND, f"Term not found: {term}")


async def search_glossary(
    query: str,
    domain: str | None = None,
    limit: int = 10,
    *,
    deps: Deps = DEFAULT_DEPS,
) -> dict:
    """Semantic search for glossary entries."""
    engine = await deps.get_search()
    find = partial(engine.search, query=query, type_filter="glossary", domain=domain)
    read = deps.get_glossary_store().read
    limit = validate_limit(limit, default=10, maximum=100)
    return await search_records(find, read, GlossaryNotFoundError, limit)


async def list_glossary(
    domain: str | None = None,
    limit: int = 50,
    *,
    deps: Deps = DEFAULT_DEPS,
) -> dict:
    """List all glossary entries with optional domain filter."""
    limit = validate_limit(limit, default=50)
    summaries = deps.get_glossary_store().list_all(domain=domain, limit=limit + 1)
    return make_list_envelope(
        [s.to_dict() for s in summaries[:limit]], truncated=len(summaries) > limit
    )


@collection_mutation
async def update_glossary_entry(
    term_or_id: str,
    term: str | None = None,
    expansion: str | None = None,
    definition: str | None = None,
    domain: str | None | UnsetType = UNSET,
    aliases: list[str] | None | UnsetType = UNSET,
    *,
    deps: Deps = DEFAULT_DEPS,
) -> dict:
    """Update an existing glossary entry. Only provided fields are updated."""
    # Validate provided fields before touching the store.
    err = _validate_update_inputs(term, expansion, definition, domain, aliases)
    if err:
        return err
    term = term.strip() if term is not None else None
    expansion = expansion.strip() if expansion is not None else None
    definition = definition.strip() if definition is not None else None
    if is_set(domain) and domain is not None:
        # "" is documented as "clear"; store it as a real NULL.
        domain = domain.strip() or None
    if is_set(aliases) and aliases is not None:
        aliases = [a.strip() for a in aliases]

    store = deps.get_glossary_store()

    # Find entry by term or ID
    entry = store.find_by_term_or_id(term_or_id)
    if not entry:
        return error_response(ErrorCode.GLOSSARY_NOT_FOUND, f"Entry not found: {term_or_id}")

    # Preflight cross-entry alias collisions. GlossaryStore.update() deletes
    # the entry's old aliases before inserting the new ones, so letting it
    # discover a collision mid-insert would leave the entry's aliases cleared.
    if is_set(aliases) and aliases is not None:
        for alias in aliases:
            existing = store.lookup(alias)
            if existing is not None and existing.id != entry.id:
                return error_response(ErrorCode.DUPLICATE, f"Term '{alias}' already exists")

    try:
        await prepare_collection_mutation(deps.mutation_indexer)
        updated = store.update(
            entry_id=entry.id,
            term=term,
            expansion=expansion,
            definition=definition,
            domain=domain,  # UNSET means not provided, None means clear
            aliases=aliases,  # UNSET means not provided, [] means clear
        )

        # Re-index
        try:
            indexer = await deps.get_glossary_indexer()
            await indexer.index_entry(updated.id, retry_timeout=settings.interactive_retry_timeout)
        except Exception as e:
            logger.warning(f"Failed to re-index glossary entry: {e}")

        # Mark fact sources as modified
        integrity = deps.get_integrity_manager()
        try:
            sources_marked = integrity.mark_glossary_modified(updated.id)
            if sources_marked > 0:
                logger.info(
                    f"Marked {sources_marked} fact sources as modified for glossary {updated.id}"
                )
        except Exception as e:
            logger.warning(f"Failed to mark fact sources as modified: {e}")

        return updated.to_dict()

    except TermExistsError as e:
        return error_response(ErrorCode.DUPLICATE, f"Term '{e.term}' already exists")
    except GlossaryNotFoundError:
        return error_response(ErrorCode.GLOSSARY_NOT_FOUND, f"Entry not found: {term_or_id}")


@collection_mutation
async def delete_glossary_entry(term_or_id: str, *, deps: Deps = DEFAULT_DEPS) -> dict:
    """Delete a glossary entry by term or UUID."""
    store = deps.get_glossary_store()
    integrity = deps.get_integrity_manager()

    # Find entry by term or ID
    entry = store.find_by_term_or_id(term_or_id)
    if not entry:
        return error_response(ErrorCode.GLOSSARY_NOT_FOUND, f"Entry not found: {term_or_id}")

    term = entry.term
    entry_id = entry.id

    # Delete
    await prepare_collection_mutation(deps.mutation_indexer)
    store.delete(entry_id)

    # Remove from index
    try:
        indexer = await deps.get_glossary_indexer()
        await indexer.delete_entry_index(entry_id)
    except Exception as e:
        logger.warning(f"Failed to remove glossary entry from index: {e}")

    # Mark fact sources as deleted
    try:
        sources_marked = integrity.mark_glossary_deleted(entry_id)
        if sources_marked > 0:
            logger.info(f"Marked {sources_marked} fact sources as deleted for glossary {entry_id}")
    except Exception as e:
        logger.warning(f"Failed to mark fact sources as deleted: {e}")

    return {"success": True, "deleted_term": term, "deleted_id": str(entry_id)}


async def query_glossary(
    query: str | None = None,
    term: str | None = None,
    domain: str | None = None,
    limit: int = 20,
    *,
    deps: Deps = DEFAULT_DEPS,
) -> dict:
    """Look up an exact term, search by meaning, or list entries."""
    if term is not None:
        if query is not None or domain is not None:
            return error_response(
                ErrorCode.INVALID_INPUT, "term cannot be combined with query or domain"
            )
        return await lookup_term(term=term, deps=deps)
    if query is not None:
        error = _require_text(query, "query")
        return error or await search_glossary(query=query, domain=domain, limit=limit, deps=deps)
    return await list_glossary(domain=domain, limit=limit, deps=deps)


async def set_glossary_entry(
    term_or_id: str,
    term: str | None = None,
    expansion: str | None = None,
    definition: str | None = None,
    domain: str | None | UnsetType = UNSET,
    aliases: list[str] | None | UnsetType = UNSET,
    *,
    deps: Deps = DEFAULT_DEPS,
) -> dict:
    """Update the supplied fields of an entry, or create it if it does not exist."""
    if deps.get_glossary_store().find_by_term_or_id(term_or_id):
        return await update_glossary_entry(
            term_or_id=term_or_id,
            term=term,
            expansion=expansion,
            definition=definition,
            domain=domain,
            aliases=aliases,
            deps=deps,
        )
    # A rename or a UUID can only refer to an entry that should already exist.
    if term is not None or _is_uuid(term_or_id):
        return error_response(ErrorCode.GLOSSARY_NOT_FOUND, f"Entry not found: {term_or_id}")
    if expansion is None or definition is None:
        return error_response(
            ErrorCode.INVALID_INPUT,
            f"Entry not found: {term_or_id}. A new entry needs an expansion and a definition",
        )
    return await add_glossary_entry(
        term=term_or_id,
        expansion=expansion,
        definition=definition,
        domain=domain if is_set(domain) else None,
        aliases=aliases if is_set(aliases) else None,
        deps=deps,
    )


def _is_uuid(value: str) -> bool:
    try:
        UUID(value)
    except ValueError:
        return False
    return True
