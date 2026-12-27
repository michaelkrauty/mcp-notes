"""Filesystem, history and search outcomes of failed note writes."""

from pathlib import Path
from unittest.mock import AsyncMock, MagicMock, Mock, patch
from uuid import uuid4

import pytest

from mcp_notes.ops import Deps, categories, notes, search, tags
from mcp_notes.services.note_service import NoteService
from mcp_notes.settings import settings
from mcp_notes.singletons import get_note_service
from mcp_notes.storage.filesystem import NoteStore
from mcp_notes.storage.git import GitManager
from mcp_notes.storage.parser import serialize_note


@pytest.fixture
def service(tmp_path, monkeypatch):
    monkeypatch.setattr(settings, "git_enabled", True)
    git = GitManager(tmp_path)
    indexer = MagicMock(
        index_note=AsyncMock(), delete_note_index=AsyncMock(), index_all=AsyncMock()
    )
    integrity = Mock(mark_note_deleted=Mock(return_value=0))
    yield NoteService(NoteStore(tmp_path), git, indexer, integrity)
    git.close()


def dependencies(service):
    getter = AsyncMock(return_value=service._indexer)
    return Deps(
        get_store=lambda: service._store,
        get_git=lambda: service._git,
        get_note_service=AsyncMock(return_value=service),
        get_indexer=getter,
        mutation_indexer=getter,
    )


@pytest.mark.parametrize("failure", ["unlink", "edit", "marker"])
@pytest.mark.usefixtures("tmp_notes_dir", "offline_collection")
async def test_delete_records_nothing_if_the_file_cannot_be_removed(failure, monkeypatch):
    service = await get_note_service()
    note = (await service.create("First", "body")).note
    git = service._git
    head = git.repo.head.commit
    expected = note.content
    if failure == "unlink":
        unlink = Path.unlink

        def fail_source(path, *args, **kwargs):
            if path == note.path:
                raise PermissionError("cannot unlink")
            return unlink(path, *args, **kwargs)

        monkeypatch.setattr(Path, "unlink", fail_source)
    elif failure == "marker":
        monkeypatch.setattr(
            "mcp_notes.storage.filesystem._atomic_write", Mock(side_effect=OSError("disk full"))
        )
    else:
        expected += " newer edit"
        checkpoint = git.checkpoint

        def edit_after_checkpoint(*args):
            sha = checkpoint(*args)
            note.path.write_text(expected)
            return sha

        monkeypatch.setattr(git, "checkpoint", edit_after_checkpoint)

    result = await service.delete(note.id)

    assert result.error_code == "internal_error"
    assert service._store.read(note.id).content == expected
    assert git.repo.head.commit == head
    assert not git.repo.index.diff("HEAD")
    assert (await search.search_notes("title:first", files=True))["results"] == [str(note.path)]


@pytest.mark.parametrize("replaced", [None, "same-id", "unrelated"])
async def test_failed_delete_commit_restores_only_an_absent_file(service, replaced):
    note = (await service.create("First", "body")).note
    original = note.content.replace("\n", "\r\n").encode()
    note.path.write_bytes(original)
    service._indexer.reset_mock()
    expected = {None: original, "same-id": original + b" newer edit", "unrelated": b"draft"}

    def fail_delete(*args):
        assert not note.path.exists()
        if replaced:
            note.path.write_bytes(expected[replaced])

    with patch.object(service._git, "commit_delete", fail_delete):
        result = await service.delete(note.id)

    assert result.error_code == "internal_error"
    assert note.path.read_bytes() == expected[replaced]
    assert service._store.get_note_path(note.id) == (None if replaced == "unrelated" else note.path)
    assert not service._git.repo.index.diff("HEAD")
    assert not service._git.repo.head.commit.message.startswith("Delete")
    service._indexer.index_note.assert_awaited_once()
    service._store.retry_deleted_sources(service._integrity.mark_note_deleted)
    service._integrity.mark_note_deleted.assert_not_called()
    assert not list(service._store.uuid_index.index_dir.glob("*.deleting"))
    if replaced is None:
        moved = note.path.rename(note.path.with_name("recovered.md"))
        assert service._store.read(note.id).path == moved


async def test_delete_preflight_discovers_imports_without_repeated_scans(service):
    store = service._store
    await service.create("Seed", "populate the index")
    note_id = uuid4()
    path = store.notes_dir / "plaintext.md"
    path.write_text(serialize_note(note_id, "Imported", "body"))
    deps = dependencies(service)

    with patch.object(store.uuid_index, "rebuild", wraps=store.uuid_index.rebuild) as rebuild:
        result = await notes.delete_notes([str(note_id), str(uuid4()), str(uuid4())], deps=deps)
        assert result["error_code"] == "note_not_found" and str(note_id) not in result["message"]
        assert path.is_file()
        rebuild.assert_called_once()

    assert await notes.delete_notes([str(note_id)], deps=deps) == {
        "success": True,
        "deleted_id": str(note_id),
    }
    assert not path.exists()


@pytest.mark.parametrize(
    ("operation", "args", "commit"),
    [
        (categories.move_category, ("old", "new"), "commit_move"),
        (tags.merge_tags, (["old"], "new"), "commit_update"),
    ],
)
@pytest.mark.parametrize("failure", [None, "checkpoint", "commit", "timeout"])
async def test_bulk_rewrites_version_external_changes(service, operation, args, commit, failure):
    note = (await service.create("First", "body", tags=["old"], category="old")).note
    git = service._git
    edited = note.content.replace("title:", "extra: external\ntitle:") + " edited"
    note.path.write_text(edited)

    if failure:
        method = "checkpoint" if failure == "checkpoint" else commit
        error = TimeoutError("busy") if failure == "timeout" else None
        with patch.object(git, method, return_value=None, side_effect=error):
            result = await operation(*args, dry_run=False, deps=dependencies(service))
        assert result["error_code"] == "internal_error"
    else:
        result = await operation(*args, dry_run=False, deps=dependencies(service))
        assert result == {"updated_count": 1}

    current = service._store.read(note.id)
    if failure == "checkpoint":
        assert current.path == note.path and current.content == edited
        service._indexer.index_all.assert_not_awaited()
        return
    service._indexer.index_all.assert_awaited_once()
    assert current.content.endswith(" edited")
    assert (current.category if commit == "commit_move" else current.tags[0]) == "new"
    if failure:
        assert result["details"]["id"] == str(note.id)
        assert result["details"]["path"] == str(current.path)
    prior = git.repo.head.commit if failure else git.repo.head.commit.parents[0]
    saved = prior.tree / str(note.path.relative_to(git.base_dir))
    assert saved.data_stream.read() == edited.encode()


@pytest.mark.parametrize("field", ["tags", "category"])
async def test_bulk_stops_before_overwriting_newer_metadata(service, field):
    store = service._store
    for title in ("First", "Second", "Third"):
        await service.create(title, "body", tags=["old"], category="old")
    snapshot = store.list_all()
    first, second, third = snapshot
    change = {"tags": ["old", "added"]} if field == "tags" else {"category": "elsewhere"}
    edited = store.update(second.id, **change)
    deps = dependencies(service)
    with patch.object(store, "list_all", return_value=snapshot):
        if field == "tags":
            result = await tags.merge_tags(["old"], "new", dry_run=False, deps=deps)
        else:
            result = await categories.move_category("old", "new", dry_run=False, deps=deps)

    assert result["error_code"] == "internal_error"
    assert result["details"]["updated_count"] == 1
    assert getattr(store.read(first.id), field) == (["new"] if field == "tags" else "new")
    assert store.read(second.id) == edited
    assert store.get_summary(third.id) == third
    service._indexer.index_all.assert_awaited_once()
