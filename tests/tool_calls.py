"""One helper per operation, each calling the MCP tool that provides it."""

from vector_core.errors import is_error_response

from mcp_notes.server import (
    get_status,
    index_notes,
    manage_facts,
    manage_glossary,
    organize_notes,
    query_facts,
    query_glossary,
    read_note,
    search_notes,
    update_note,
)


async def find_similar_notes(note_id, limit=5):
    return await search_notes(similar_to=note_id, limit=limit)


async def get_note_history(note_id, limit=10):
    result = await read_note(note_id, include_history=True, history_limit=limit)
    return [result] if is_error_response(result) else result["history"]


async def get_note_links(note_id):
    result = await read_note(note_id, include_links=True)
    return result if is_error_response(result) else result["links"]


async def restore_note_version(note_id, version_id):
    return await update_note(note_id, restore_version=version_id)


async def list_tags():
    return await organize_notes("list_tags")


async def rename_tag(old_tag, new_tag):
    return await organize_notes("rename_tag", old_tag=old_tag, new_tag=new_tag)


async def merge_tags(source_tags, target_tag):
    return await organize_notes("merge_tags", source_tags=source_tags, target_tag=target_tag)


async def list_categories():
    return await organize_notes("list_categories")


async def move_category(old_path, new_path):
    return await organize_notes("move_category", old_path=old_path, new_path=new_path)


async def reindex_notes():
    return await index_notes(force=True)


async def check_note_health():
    return (await get_status())["health"]


async def get_embedding_status():
    return (await get_status())["embedding"]


async def add_glossary_entry(term, expansion, definition, **fields):
    return await manage_glossary(
        "add", term=term, expansion=expansion, definition=definition, **fields
    )


async def update_glossary_entry(term_or_id, **fields):
    return await manage_glossary("update", term_or_id=term_or_id, **fields)


async def delete_glossary_entry(term_or_id):
    return await manage_glossary("delete", term_or_id=term_or_id)


async def lookup_term(term):
    return await query_glossary(term=term)


async def search_glossary(query, **options):
    return await query_glossary(query=query, **options)


async def list_glossary(**options):
    return await query_glossary(**options)


async def add_fact(subject, predicate, object, **fields):
    return await manage_facts("add", subject=subject, predicate=predicate, object=object, **fields)


async def add_facts_batch(facts):
    return await manage_facts("add_batch", facts=facts)


async def update_fact(fact_id, **fields):
    return await manage_facts("update", fact_id=fact_id, **fields)


async def delete_fact(fact_id):
    return await manage_facts("delete", fact_id=fact_id)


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
    result = await manage_facts("verify", **options)
    return [result] if is_error_response(result) else result["stale"]


async def revalidate_fact_sources(**options):
    return await manage_facts("revalidate", **options)
