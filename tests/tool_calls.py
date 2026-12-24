"""One helper per operation, each calling the MCP tool that provides it.

A tool reports an error as an MCP result and a list in an envelope. The helpers
return the code and message of the former, and only the results of the latter.
"""

import functools

from mcp.types import CallToolResult
from vector_core.errors import is_error_response

from mcp_notes.ops import facts as _ops
from mcp_notes.tools import facts as _tools
from mcp_notes.tools.facts import add_facts as _add_facts
from mcp_notes.tools.facts import delete_fact as _delete_fact
from mcp_notes.tools.facts import edit_fact as _edit_fact
from mcp_notes.tools.facts import query_facts as _query_facts
from mcp_notes.tools.facts import revalidate_sources as _revalidate_sources
from mcp_notes.tools.facts import verify_facts as _verify_facts
from mcp_notes.tools.glossary import manage_glossary as _manage_glossary
from mcp_notes.tools.glossary import query_glossary as _query_glossary
from mcp_notes.tools.health import get_status as _get_status
from mcp_notes.tools.health import index_notes as _index_notes
from mcp_notes.tools.notes import create_note as _create_note
from mcp_notes.tools.notes import delete_note as _delete_note
from mcp_notes.tools.notes import read_note as _read_note
from mcp_notes.tools.notes import update_note as _update_note
from mcp_notes.tools.organize import list_organization as _list_organization
from mcp_notes.tools.organize import organize_notes as _organize_notes
from mcp_notes.tools.search import list_notes as _list_notes
from mcp_notes.tools.search import search_notes as _search_notes


def unwrap(result):
    """Return an error as a dict with error_code and message, and a list without its envelope."""
    if isinstance(result, CallToolResult):
        assert result.is_error
        assert set(result.structured_content) == {"error"}
        error = dict(result.structured_content["error"])
        return {"error_code": error.pop("code"), **error}
    if isinstance(result, dict) and {"results", "truncated", "notes"} <= result.keys():
        return result["results"]
    return result


def _direct(tool):
    @functools.wraps(tool)
    async def call(*args, **kwargs):
        return unwrap(await tool(*args, **kwargs))

    return call


create_note = _direct(_create_note)
read_note = _direct(_read_note)
update_note = _direct(_update_note)
delete_note = _direct(_delete_note)
search_notes = _direct(_search_notes)
list_notes = _direct(_list_notes)
query_glossary = _direct(_query_glossary)
query_facts = _direct(_query_facts)
delete_fact = _direct(_delete_fact)
update_fact = _direct(_edit_fact)
revalidate_fact_sources = _direct(_revalidate_sources)
get_status = _direct(_get_status)
index_notes = _direct(_index_notes)


async def find_similar_notes(note_id, limit=5):
    return await search_notes(similar_to=note_id, limit=limit)


async def get_note_history(note_id, limit=10):
    result = await read_note(note_id, include_history=True, history_limit=limit)
    return result if is_error_response(result) else result["history"]


async def get_note_links(note_id):
    result = await read_note(note_id, include_links=True)
    return result if is_error_response(result) else result["links"]


async def restore_note_version(note_id, version_id):
    return await update_note(note_id, restore_version=version_id)


async def list_tags():
    return unwrap(await _list_organization("tags"))


async def list_categories():
    return unwrap(await _list_organization("categories"))


async def rename_tag(old_tag, new_tag):
    return unwrap(await _organize_notes("tag", [old_tag], new_tag, dry_run=False))


async def merge_tags(source_tags, target_tag):
    return unwrap(await _organize_notes("tag", source_tags, target_tag, dry_run=False))


async def move_category(old_path, new_path):
    return unwrap(await _organize_notes("category", [old_path], new_path, dry_run=False))


async def reindex_notes():
    return await index_notes(force=True)


async def check_note_health():
    return (await get_status())["health"]


async def get_embedding_status():
    return (await get_status())["embedding"]


async def add_glossary_entry(term, expansion, definition, **fields):
    return unwrap(
        await _manage_glossary(
            "add", term=term, expansion=expansion, definition=definition, **fields
        )
    )


async def update_glossary_entry(term_or_id, **fields):
    return unwrap(await _manage_glossary("update", term_or_id=term_or_id, **fields))


async def delete_glossary_entry(term_or_id):
    return unwrap(await _manage_glossary("delete", term_or_id=term_or_id))


async def lookup_term(term):
    return await query_glossary(term=term)


async def search_glossary(query, **options):
    return await query_glossary(query=query, **options)


async def list_glossary(**options):
    return await query_glossary(**options)


async def add_fact(subject, predicate, object, **fields):
    """The operation behind `notes facts add`, with the dependencies of the tools."""
    return await _ops.add_fact(subject, predicate, object, **fields, deps=_tools._deps())


async def add_facts_batch(facts):
    """The operation behind add_facts and `notes facts add -F`, whose rows are not typed."""
    return await _ops.add_facts_batch(facts, deps=_tools._deps())


async def add_facts(facts):
    return unwrap(await _add_facts(facts))


async def list_facts(**options):
    return await query_facts(**options)


async def search_facts(query, **options):
    return await query_facts(query=query, **options)


async def get_entity(name, entity_type=None):
    return await query_facts(entity=name, subject_type=entity_type)


async def get_neighbors(entity, entity_type=None):
    return await query_facts(neighbors_of=entity, subject_type=entity_type)


async def find_connections(
    source_entity, target_entity=None, source_type=None, target_type=None, **options
):
    return await query_facts(
        connect_from=source_entity,
        connect_to=target_entity,
        subject_type=source_type,
        object_type=target_type,
        **options,
    )


async def get_facts_with_stale_sources(**options):
    return unwrap(await _verify_facts(**options))
