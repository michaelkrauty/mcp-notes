"""Glossary tools."""

import warnings
from typing import Literal

from pydantic.json_schema import PydanticJsonSchemaWarning
from vector_core import UNSET, UnsetType, is_set
from vector_core.mcp import wrap_mcp_error_envelope

from mcp_notes.app import mcp
from mcp_notes.ops import Deps
from mcp_notes.ops import glossary as _ops
from mcp_notes.singletons import (
    get_glossary_indexer,
    get_glossary_store,
    get_integrity_manager,
    get_search,
)
from mcp_notes.tools import mutation
from mcp_notes.tools.annotations import DESTRUCTIVE, READ_ONLY, Limit
from mcp_notes.tools.errors import missing_arguments, report_exceptions, unexpected_arguments

# Suppress warning for UNSET sentinel (intentionally non-JSON-serializable)
warnings.filterwarnings(
    "ignore",
    category=PydanticJsonSchemaWarning,
    message=".*UNSET.*",
)


def _deps() -> Deps:
    # Resolved per call so patches of this module's getters take effect.
    return Deps(
        get_glossary_store=get_glossary_store,
        get_integrity_manager=get_integrity_manager,
        get_search=get_search,
        get_glossary_indexer=get_glossary_indexer,
        mutation_indexer=mutation.get_indexer,
    )


@mcp.tool(annotations=READ_ONLY)
@wrap_mcp_error_envelope
@report_exceptions
async def query_glossary(
    query: str | None = None,
    term: str | None = None,
    domain: str | None = None,
    limit: Limit = 20,
) -> dict:
    """
    Look up a term, search entries by meaning, or list all entries.

    Args:
        query: Search by meaning
        term: Look up this exact term or alias (case-insensitive). Use it alone
        domain: Only search or list entries in this domain
        limit: Max results (up to 100 when searching)
    """
    return await _ops.query_glossary(
        query=query, term=term, domain=domain, limit=limit, deps=_deps()
    )


@mcp.tool(annotations=DESTRUCTIVE)
@wrap_mcp_error_envelope
@report_exceptions
async def manage_glossary(
    action: Literal["add", "update", "delete"],
    term_or_id: str | None = None,
    term: str | None = None,
    expansion: str | None = None,
    definition: str | None = None,
    domain: str | None | UnsetType = UNSET,
    aliases: list[str] | None | UnsetType = UNSET,
) -> dict:
    """
    Add, update or delete a glossary entry.

    Args:
        action: add needs term, expansion and definition. update and delete need term_or_id
        term_or_id: Existing term (case-insensitive), alias or UUID
        term: Term to add, or the new name when updating
        expansion: Expanded form, such as "Application Programming Interface"
        definition: Definition
        domain: Subject area, such as "software" ("" or null clears)
        aliases: Alternative terms, replacing existing ones ([] or null clears)
    """
    if action == "add":
        if error := unexpected_arguments(action, term_or_id=term_or_id):
            return error
        if term is None or expansion is None or definition is None:
            return missing_arguments(action, term=term, expansion=expansion, definition=definition)
        return await _ops.add_glossary_entry(
            term=term,
            expansion=expansion,
            definition=definition,
            domain=domain if is_set(domain) else None,
            aliases=aliases if is_set(aliases) else None,
            deps=_deps(),
        )
    if term_or_id is None:
        return missing_arguments(action, term_or_id=term_or_id)
    if action == "delete":
        error = unexpected_arguments(
            action,
            term=term,
            expansion=expansion,
            definition=definition,
            domain=domain,
            aliases=aliases,
        )
        return error or await _ops.delete_glossary_entry(term_or_id=term_or_id, deps=_deps())
    return await _ops.update_glossary_entry(
        term_or_id=term_or_id,
        term=term,
        expansion=expansion,
        definition=definition,
        domain=domain,
        aliases=aliases,
        deps=_deps(),
    )
