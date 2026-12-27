"""Edits outside the tools reach search, the index report and the sources of facts."""

import os
from unittest.mock import AsyncMock
from uuid import UUID, uuid4

import pytest
from qdrant_client import models
from vector_core.storage.qdrant import QdrantConnectionError

from mcp_notes import cli
from mcp_notes.ops import health
from mcp_notes.ops.integrity import verify_facts
from mcp_notes.ops.notes import read_notes
from mcp_notes.ops.search import search_notes
from mcp_notes.ops.tags import merge_tags
from mcp_notes.singletons import get_git, get_indexer, get_store
from mcp_notes.tools import health as health_tools
from tests.tool_calls import (
    add_fact,
    add_facts_batch,
    create_note,
    delete_note,
    index_notes,
    restore_note_version,
    revalidate_fact_sources,
    update_note,
)

pytestmark = pytest.mark.usefixtures("tmp_notes_dir", "offline_collection")


async def cited_note(content="Project uses Alpha"):
    """A note that a fact cites, next to one that keeps the directory from being empty."""
    await create_note(title="Other", content="Other")
    note = await create_note(title="Source", content=content, tags=["old"])
    await add_fact("Project", "uses", "Alpha", source_type="note", source_id=note["id"])
    return note["id"], get_store().get_note_path(UUID(note["id"]))


async def statuses():
    return (await verify_facts())["statistics"]["by_status"]


def replace(path, old, new):
    path.write_text(path.read_text().replace(old, new))


@pytest.mark.parametrize("how", ["index", "force", "metadata edit"])
async def test_edited_source_is_marked_once(how):
    note_id, path = await cited_note()
    replace(path, "Alpha", "Beta")
    if how == "metadata edit":
        await update_note(note_id, title="New title")
    else:
        await index_notes(force=how == "force")
    assert await statuses() == {"modified": 1}

    await revalidate_fact_sources(source_id=note_id)
    await index_notes(force=True)
    assert await statuses() == {"active": 1}


async def test_unchanged_text_does_not_make_a_source_stale():
    _, path = await cited_note()
    replace(path, "title: Source", "title: Renamed")
    await index_notes()
    await merge_tags(["old"], "new", dry_run=False)
    await index_notes(force=True)
    assert await statuses() == {"active": 1}


async def test_fact_added_after_the_edit_is_current():
    note = await create_note(title="Source", content="Project uses Alpha")
    replace(get_store().get_note_path(UUID(note["id"])), "Alpha", "Beta")
    await add_fact("Project", "uses", "Beta", source_type="note", source_id=note["id"])
    await index_notes()
    assert await statuses() == {"active": 1}


async def test_only_facts_older_than_the_edit_are_marked():
    note_id, path = await cited_note()
    replace(path, "Alpha", "Beta")
    await add_fact("Project", "uses", "Beta", source_type="note", source_id=note_id)
    await index_notes()
    assert await statuses() == {"active": 1, "modified": 1}
    (stale,) = (await verify_facts())["results"]
    assert stale["object"] == "Alpha"


async def test_fact_added_after_the_edit_survives_a_metadata_change():
    note_id, path = await cited_note()
    replace(path, "Alpha", "Beta")
    await add_fact("Project", "uses", "Beta", source_type="note", source_id=note_id)
    await update_note(note_id, title="New title")
    await index_notes()
    (stale,) = (await verify_facts())["results"]
    assert stale["object"] == "Alpha"


@pytest.mark.parametrize("by", ["source_id", "fact_id"])
async def test_fact_revalidated_after_the_edit_survives_a_metadata_change(by):
    note_id, path = await cited_note()
    replace(path, "Alpha", "Beta")
    await index_notes()
    (stale,) = (await verify_facts())["results"]
    replace(path, "Beta", "Alpha again")
    await revalidate_fact_sources(**{by: note_id if by == "source_id" else stale["id"]})
    await update_note(note_id, title="New title")
    await index_notes()
    assert await statuses() == {"active": 1}


async def test_category_search_finds_passages_without_a_summary(offline_collection):
    await create_note(title="Source", content="Project uses Alpha", category="work/tools")
    only = models.FieldCondition(key="type", match=models.MatchValue(value="note"))
    for collection in (await offline_collection.get_collections()).collections:
        await offline_collection.delete(collection.name, models.Filter(must=[only]))
    assert (await search_notes("Alpha category:work"))["results"]
    assert not (await search_notes("Alpha category:home"))["results"]


@pytest.mark.parametrize("batch", [False, True])
@pytest.mark.parametrize("change", ["edit", "delete", "none"])
async def test_source_that_was_never_indexed_is_tracked(change, batch):
    await create_note(title="Other", content="Other")
    # Written by another program, and not seen by an index pass before the fact is added.
    note = get_store().create("Source", "Project uses Alpha")
    fact = {"subject": "Project", "predicate": "uses", "object": "Alpha"}
    fact |= {"source_type": "note", "source_id": str(note.id)}
    if batch:
        await add_facts_batch([fact])
    else:
        await add_fact(**fact)
    if change == "edit":
        replace(note.path, "Alpha", "Beta")
    elif change == "delete":
        note.path.unlink()
    await index_notes()
    expected = {"edit": "modified", "delete": "deleted", "none": "active"}[change]
    assert await statuses() == {expected: 1}


async def test_deleted_source_that_returns_needs_review():
    _, path = await cited_note()
    away = path.with_suffix(".away")
    os.rename(path, away)
    await index_notes()
    assert await statuses() == {"deleted": 1}
    os.rename(away, path)
    await index_notes()
    assert await statuses() == {"modified": 1}


@pytest.mark.parametrize("deleted", [False, True])
async def test_restored_source_needs_review(deleted):
    note_id, path = await cited_note()
    first = get_git().get_history(UUID(note_id), path=path)[-1].commit_sha
    if deleted:
        await delete_note(note_id)
    else:
        await update_note(note_id, content="Project uses Beta")
        await revalidate_fact_sources(source_id=note_id)
    await restore_note_version(note_id, first)
    assert await statuses() == {"modified": 1}


async def test_index_reports_files_that_are_no_notes():
    path = get_store().notes_dir / "plain.md"
    path.write_text("giraffe\n")
    report = await index_notes()
    assert report["index_healthy"] and report["notes"]["parse_errors"] == 1
    (detail,) = report["notes"]["parse_error_details"]
    assert detail["path"] == str(path) and "frontmatter" in detail["message"]


@pytest.mark.parametrize("target", ["{}", "notes/plain.md", "plain.md"])
async def test_path_error_gives_the_reason(target):
    store = get_store()
    path = store.notes_dir / "plain.md"
    path.write_text("---\ntitle: Plain\n---\ngiraffe\n")
    message = (await read_notes([target.format(path)]))["message"]
    assert str(path) in message and "missing required field: id" in message


async def test_path_error_names_the_original_of_a_copy():
    _, path = await cited_note()
    copy = path.with_name("copy.md")
    copy.write_text(path.read_text())
    assert f"belongs to {path}" in (await read_notes([str(copy)]))["message"]


async def test_category_includes_its_children():
    for category in ("work", "work/sub", "work-related", "home"):
        await create_note(title=category, content="ferrule", category=category)
    for query, category in (("ferrule", "Work"), ("ferrule category:work", None), ("", "work")):
        found = await search_notes(query, category=category)
        assert {hit["category"] for hit in found["results"]} == {"work", "work/sub"}
    assert (await search_notes("ferrule", category="wor"))["results"] == []


async def test_quoted_title_and_tag():
    await create_note(title="Release plan", content="ferrule", tags=["my tag"])
    await create_note(title="Release", content="ferrule plan")
    for query in ('ferrule title:"Release plan"', 'ferrule tag:"my tag"'):
        found = await search_notes(query)
        assert {hit["title"] for hit in found["results"]} == {"Release plan"}


async def test_limit_counts_notes_with_one_passage_once():
    for i in range(6):
        await create_note(title=f"Doc {i}", content=f"ferrule item {i}")
    found = await search_notes("ferrule", limit=6)
    assert len({hit["id"] for hit in found["results"]}) == 6
    assert not found["truncated"]


async def test_distinct_passages_of_a_note_are_kept():
    await create_note(title="Long", content="# One\nferrule first\n# Two\nferrule second\n")
    found = await search_notes("ferrule")
    texts = [hit["excerpt"] for hit in found["results"]]
    assert len(texts) == 2 and sum("first" in text for text in texts) == 1


async def test_status_without_qdrant_keeps_note_health(monkeypatch):
    note = await create_note(title="Broken", content=f"[[{uuid4()}]]")
    storage = (await get_indexer()).storage
    monkeypatch.setattr(storage, "url", "http://user:secret@qdrant.invalid:1")
    failure = QdrantConnectionError("All connection attempts failed")
    monkeypatch.setattr(storage, "get_client", AsyncMock(side_effect=failure))
    status = await health_tools.get_status()
    assert status["health"]["broken_link_details"][0]["source_note_id"] == note["id"]
    error = status["embedding"]["error"]
    assert "Qdrant at http://" in error and "qdrant.invalid:1" in error and "secret" not in error
    assert status["embedding"]["generations"] == []
    assert cli._shortfall("status", status) == error

    monkeypatch.setattr(storage, "get_client", AsyncMock(side_effect=RuntimeError("bug")))
    with pytest.raises(RuntimeError):
        await health.get_status()
