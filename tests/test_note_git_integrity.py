"""Git recovery and history over a shared Markdown store."""

import os
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path
from threading import Barrier
from unittest.mock import AsyncMock, Mock, patch
from uuid import uuid4

import pytest
from git import Git, GitCommandError, IndexFile

from mcp_notes.services.note_service import NoteService
from mcp_notes.settings import settings
from mcp_notes.storage.filesystem import NoteStore
from mcp_notes.storage.git import GitManager
from mcp_notes.storage.parser import serialize_note


@pytest.fixture
def service(tmp_path, monkeypatch):
    monkeypatch.setattr(settings, "git_enabled", True)
    git = GitManager(tmp_path)
    integrity = Mock(**{"mark_note_modified.return_value": 0, "mark_note_deleted.return_value": 0})
    yield NoteService(NoteStore(tmp_path), git, AsyncMock(), integrity)
    git.close()


async def test_auto_commit_leaves_unrelated_staged_changes_alone(service, tmp_path):
    repo = service._git.repo
    staged = tmp_path / "draft.txt"
    staged.write_text("staged")
    repo.index.add([staged.name])
    staged.write_text("unstaged")
    note = (await service.create("Title", "body")).note
    await service.update(note.id, category="moved")
    await service.delete(note.id)

    assert not list(repo.iter_commits(paths=staged.name))
    assert repo.git.show(":draft.txt") == "staged"
    assert staged.read_text() == "unstaged"


async def test_native_commit_keeps_the_last_note_edit(service, tmp_path):
    note = (await service.create("Title", "original")).note
    repo = service._git.repo
    other = tmp_path / "other"
    other.write_text("first")
    repo.git.add(other.name)
    repo.git.commit("-m", "Populate the index tree cache")

    edited = (await service.update(note.id, content="edited")).note
    expected_tree = repo.head.commit.tree.hexsha
    index_tree = repo.git.write_tree()
    other.write_text("second")
    repo.git.add(other.name)
    repo.git.commit("-m", "Another unrelated change")

    assert index_tree == expected_tree
    assert repo.git.show(f"HEAD:{note.path.relative_to(tmp_path)}") == edited.content


@pytest.mark.parametrize("advance_head", [False, True])
async def test_native_writer_between_commit_and_publication(service, tmp_path, advance_head):
    note = (await service.create("Title", "original")).note
    git = service._git
    repo = git.repo
    other = tmp_path / "other"
    original = IndexFile.commit

    def commit_and_stage(*args, **kwargs):
        commit = original(*args, **kwargs)
        other.write_text("staged")
        repo.git.add(other.name)
        if advance_head:
            repo.git.commit("-m", "Native commit")
        other.write_text("unstaged")
        return commit

    note.path.write_text(note.content + " edit")
    with patch.object(IndexFile, "commit", commit_and_stage):
        sha = git.commit_update(note.id, note.title, note.path)

    assert repo.git.show(":other") == "staged"
    assert other.read_text() == "unstaged"
    if advance_head:
        assert sha is None
        assert repo.head.commit.summary == "Native commit"
        assert repo.git.write_tree() == repo.head.commit.tree.hexsha
        assert repo.git.show(f"HEAD:{note.path.relative_to(tmp_path)}") == note.content
    else:
        assert sha == repo.head.commit.hexsha
        assert "other" not in repo.head.commit.tree
        assert repo.git.diff("--cached", "--name-only") == "other"


async def test_note_commit_does_not_discard_a_conflicting_staged_edit(service, tmp_path):
    note = (await service.create("Title", "original")).note
    git = service._git
    repo = git.repo
    head = repo.head.commit
    rel = str(note.path.relative_to(tmp_path))
    note.path.write_text(note.content + " staged")
    repo.git.add(rel)
    note.path.write_text(note.content + " unstaged")

    assert git.commit_update(note.id, note.title, note.path) is None
    assert repo.head.commit == head
    assert repo.git.show(f":{rel}") == note.content + " staged"
    assert note.path.read_text() == note.content + " unstaged"


def test_competing_managers_commit_exactly_their_own_note(service, tmp_path):
    notes = [service._store.create(title, "body") for title in ("First", "Second")]
    ready = Barrier(2)

    def commit(note):
        git = GitManager(tmp_path)
        try:
            ready.wait(timeout=5)
            return git.commit_create(note.id, note.title, note.path)
        finally:
            git.close()

    with ThreadPoolExecutor(max_workers=2) as pool:
        commits = list(pool.map(commit, notes))

    repo = service._git.repo
    for note, sha in zip(notes, commits, strict=True):
        assert sha and repo.is_ancestor(repo.commit(sha), repo.head.commit)
        assert repo.git.diff_tree("--no-commit-id", "--name-only", "-r", sha) == str(
            note.path.relative_to(tmp_path)
        )
    assert not repo.is_dirty(untracked_files=True)


@pytest.mark.parametrize("failure", [None, TimeoutError("Git lock busy")])
async def test_service_reports_an_uncommitted_save_and_keeps_the_file(service, failure):
    with patch.object(service._git, "commit_create", return_value=None, side_effect=failure):
        result = await service.create("First", "body")
    assert not result.success
    saved = service._store.list_all()[0]
    assert result.metadata == {"id": str(saved.id), "path": str(saved.path)}
    assert saved.path.read_text().endswith("body")
    service._indexer.index_note.assert_awaited_once()


async def test_old_store_moves_after_another_writer_without_leaving_a_ghost(service, tmp_path):
    note = (await service.create("First", "body")).note
    stale = NoteStore(tmp_path)
    assert stale.read(note.id) == note
    await service.update(note.id, category="second")
    other = NoteService(stale, service._git, AsyncMock(), Mock())
    moved = (await other.update(note.id, category="third")).note

    repo = service._git.repo
    assert repo.git.ls_files("notes") == str(moved.path.relative_to(tmp_path))
    assert not repo.is_dirty()


async def test_history_survives_a_complete_rewrite_and_rename_then_delete(service):
    git = service._git
    note = (await service.create("First | draft", "first" * 1000)).note
    first = git.repo.head.commit.hexsha
    await service.update(note.id, title="Final", content="second" * 1000)
    await service.delete(note.id)
    history = git.get_history(note.id)
    assert [v.message for v in history] == [
        "Delete note: Final",
        "Move note: Final",
        "Create note: First | draft",
    ]
    assert history[-1].author == settings.git_user_name
    assert git.restore_version(note.id, first, "First")
    assert service._store.read(note.id).content == note.content


async def test_history_follows_a_hand_named_note_into_the_uuid_layout(service, tmp_path):
    git = service._git
    repo = git.repo
    note_id = uuid4()
    path = tmp_path / "notes" / "plain.md"
    path.parent.mkdir(exist_ok=True)
    original = serialize_note(note_id, "Handwritten", "Unchanged body.\n" * 100)
    path.write_text(original)
    repo.git.add("notes")
    repo.git.commit("-m", "Import")
    first = repo.head.commit.hexsha
    assert service._store.id_at(path) == note_id

    renamed = (await service.update(note_id, title="Retitled")).note
    moved = repo.head.commit.hexsha
    rel = str(renamed.path.relative_to(tmp_path))
    assert repo.git.log("--follow", "--format=%H", "--", rel).splitlines() == [moved, first]
    assert [v.commit_sha for v in git.get_history(note_id, path=renamed.path)] == [moved, first]
    assert git.get_version_content(note_id, first, renamed.path) == original
    assert not git.is_note_deleted_at(note_id, moved)

    assert (await service.delete(note_id)).success
    deleted = repo.head.commit.hexsha
    assert [v.commit_sha for v in git.get_history(note_id)] == [deleted, moved, first]
    assert git.is_note_deleted_at(note_id, deleted)
    assert git.restore_version(note_id, first, "Handwritten")
    assert renamed.path.read_text() == original
    assert not path.exists()


@pytest.mark.parametrize("replace_in_place", [False, True])
def test_hand_named_history_filters_reused_paths_before_limiting(
    service, tmp_path, replace_in_place
):
    git = service._git
    repo = git.repo
    old, new = uuid4(), uuid4()
    path = tmp_path / "notes" / "plain.md"
    path.parent.mkdir(exist_ok=True)

    def save(note_id, title):
        path.write_text(serialize_note(note_id, title, "body"))
        repo.git.add("notes")
        repo.git.commit("-m", title)
        return repo.head.commit.hexsha

    first = save(old, "Original")
    original = path.read_text()
    if not replace_in_place:
        path.unlink()
        repo.git.add("notes")
        repo.git.commit("-m", "Remove original")
        deleted = repo.head.commit.hexsha
    replacement = save(new, "Replacement")
    if replace_in_place:
        deleted = replacement
    edited = save(new, "Edited replacement")
    latest = path.read_text()

    assert [v.commit_sha for v in git.get_history(old, limit=2)] == [deleted, first]
    assert [v.commit_sha for v in git.get_history(new, path=path)] == [edited, replacement]
    assert git.get_version_content(old, first, path) == original
    assert git.get_version_content(new, first, path) is None
    assert git.get_version_content(old, replacement, path) is None
    assert git.is_note_deleted_at(old, deleted)
    assert not git.is_note_deleted_at(old, edited)
    assert not git.is_note_deleted_at(new, deleted)
    assert git.restore_version(old, first, "Original") is None
    assert path.read_text() == latest
    assert repo.head.commit.hexsha == edited


@pytest.mark.parametrize("imported", [False, True])
async def test_delete_preserves_the_exact_last_external_edit(service, imported):
    git = service._git
    if imported:
        note_id = uuid4()
        service._store.ensure_directories()
        path = service._store.notes_dir / "handwritten.md"
    else:
        note = (await service.create("First", "body")).note
        note_id, path = note.id, note.path
    edited = serialize_note(note_id, "Edited", "not yet committed")
    path.write_text(edited)
    assert service._store.id_at(path) == note_id

    assert (await service.delete(note_id)).success
    history = git.get_history(note_id)
    assert git.is_note_deleted_at(note_id, history[0].commit_sha)
    assert git.restore_version(note_id, history[1].commit_sha, "Edited")
    assert path.read_text() == edited


async def test_delete_stops_if_an_external_edit_cannot_be_saved(service):
    note = (await service.create("First", "body")).note
    edited = note.content + " unsaved changes"
    note.path.write_text(edited)
    with patch.object(IndexFile, "commit", side_effect=GitCommandError("git commit", 1)):
        result = await service.delete(note.id)
    assert not result.success
    assert note.path.read_text() == edited
    assert service._store.read(note.id).content == edited
    service._integrity.mark_note_deleted.assert_not_called()


@pytest.mark.parametrize("bad_version", ["other-id", "malformed", "too-large"])
async def test_restore_rejects_unreadable_or_foreign_content(service, monkeypatch, bad_version):
    note = (await service.create("First", "body")).note
    git = service._git
    monkeypatch.setattr(settings, "max_note_size_kb", 1)
    content = {
        "other-id": serialize_note(uuid4(), "Other", "wrong"),
        "malformed": "interrupted edit",
        "too-large": note.content + ("z" * 1024),
    }[bad_version]
    note.path.write_text(content)
    bad_sha = git.commit_update(note.id, "Bad", path=note.path)
    note.path.write_text(note.content)
    good_sha = git.commit_update(note.id, "Fixed", path=note.path)

    assert git.restore_version(note.id, bad_sha, note.title, note.path) is None
    assert note.path.read_text() == note.content
    assert git.repo.head.commit.hexsha == good_sha
    assert not git.repo.is_dirty()


@pytest.mark.parametrize("failure", ["commit", "write", "install"])
async def test_restore_failure_leaves_head_file_and_index_unchanged(service, failure):
    git = service._git
    note = (await service.create("First", "body")).note
    first = git.repo.head.commit.hexsha
    updated = (await service.update(note.id, content="later")).note
    head = git.repo.head.commit
    index = Path(git.repo.index.path)
    replace = os.replace

    def fail_install(src, dst):
        if Path(dst) == index:
            raise OSError("Cannot install the new index")
        return replace(src, dst)

    fault = {
        "commit": patch.object(IndexFile, "commit", side_effect=GitCommandError("git commit", 1)),
        "write": patch.object(IndexFile, "write", side_effect=OSError("Cannot write the index")),
        "install": patch.object(os, "replace", fail_install),
    }[failure]
    with fault:
        assert git.restore_version(note.id, first, note.title, note.path) is None
    assert git.repo.head.commit == head
    assert service._store.read(note.id) == updated
    assert git.repo.git.write_tree() == head.tree.hexsha
    assert not git.repo.is_dirty()


async def test_restore_rechecks_the_file_after_checkpoint(service):
    git = service._git
    note = (await service.create("First", "body")).note
    first = git.repo.head.commit.hexsha
    await service.update(note.id, content="later")
    head = git.repo.head.commit
    saved = serialize_note(note.id, note.title, "saved by editor during checkpoint")
    checkpoint = git.checkpoint

    def save_after_checkpoint(*args):
        sha = checkpoint(*args)
        note.path.write_text(saved)
        return sha

    with patch.object(git, "checkpoint", save_after_checkpoint):
        assert git.restore_version(note.id, first, note.title, note.path) is None
    assert note.path.read_text() == saved
    assert git.repo.head.commit == head
    assert git.repo.git.write_tree() == head.tree.hexsha


async def test_restore_finishes_publication_if_git_reports_a_late_ref_error(service, tmp_path):
    git = service._git
    note = (await service.create("First", "body")).note
    first = git.repo.head.commit.hexsha
    await service.update(note.id, content="later")
    (tmp_path / "other").write_text("external")
    call_process = Git._call_process

    def late_error(cmd, name, *args, **kwargs):
        result = call_process(cmd, name, *args, **kwargs)
        if name == "update_ref":
            # Native staging must not slip between the ref and index updates.
            with pytest.raises(GitCommandError, match=r"index\.lock"):
                git.repo.git.add("other")
            raise GitCommandError("git update-ref", 1)
        return result

    with patch.object(Git, "_call_process", late_error):
        sha = git.restore_version(note.id, first, note.title, note.path)
    assert sha == git.repo.head.commit.hexsha
    assert note.path.read_text() == note.content
    assert git.repo.git.write_tree() == git.repo.head.commit.tree.hexsha
    git.repo.git.add("other")
    assert git.repo.git.show(":other") == "external"
