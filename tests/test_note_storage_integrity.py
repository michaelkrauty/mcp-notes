"""Edits, copies and competing writers must not change a different note."""

from concurrent.futures import ThreadPoolExecutor
from pathlib import Path
from threading import Barrier
from uuid import uuid4

import pytest

from mcp_notes.settings import settings
from mcp_notes.storage.filesystem import NoteNotFoundError, NoteStore, NoteTooLargeError
from mcp_notes.storage.parser import (
    MAX_FRONTMATTER_SIZE,
    FrontmatterTooLargeError,
    parse_note,
    serialize_note,
)


def test_metadata_edit_preserves_handwritten_file_and_markdown(tmp_path):
    store = NoteStore(tmp_path)
    body = "    first line of code\n    second line  \n\n"
    note = store.create("Imported", body)
    path = note.path.rename(store.notes_dir / "My file.md")
    path.write_text(note.content.replace("title:", "extra: {nested: [one, two]}\ntitle:"))
    assert store.id_at(path) == note.id

    updated = store.update(note.id, tags=["tag"])

    assert updated.path == path
    assert path.read_text().endswith("---\n\n" + body)
    assert parse_note(updated.content).raw_frontmatter["extra"] == {"nested": ["one", "two"]}


@pytest.mark.parametrize("create", [True, False])
@pytest.mark.parametrize("field", ["content", "title"])
def test_write_never_publishes_an_unreadable_note(tmp_path, monkeypatch, create, field):
    store = NoteStore(tmp_path)
    note = store.create("Existing", "original")
    if field == "content":
        monkeypatch.setattr(settings, "max_note_size_kb", 1)
        value, error = "é" * 500, NoteTooLargeError
    else:
        value, error = "t" * MAX_FRONTMATTER_SIZE, FrontmatterTooLargeError

    with pytest.raises(error):
        if create:
            store.create(**{"title": "New", "content": "body", field: value})
        else:
            store.update(note.id, **{field: value})

    assert store.read(note.id) == note
    assert store.count() == store.uuid_index.count() == 1


@pytest.mark.parametrize("operation", ["read", "get_summary", "update", "delete"])
def test_replaced_file_is_not_the_indexed_note(tmp_path, operation):
    store = NoteStore(tmp_path)
    note = store.create("Original", "first")
    replacement = serialize_note(uuid4(), "Other", "second")
    note.path.write_text(replacement)

    with pytest.raises(ValueError, match="ID"):
        getattr(store, operation)(note.id)

    assert store.id_at(note.path) is None
    assert not store.list_all()
    assert [e.path for e in store.get_parse_errors()] == [note.path]
    assert note.path.read_text() == replacement


def test_duplicate_frontmatter_id_does_not_pick_the_last_one(tmp_path):
    store = NoteStore(tmp_path)
    note = store.create("Original", "first")
    text = note.content.replace("id:", f"id: {uuid4()}\nid:")
    note.path.write_text(text)
    with pytest.raises(ValueError, match="duplicate"):
        store.update(note.id, content="new")
    assert note.path.read_text() == text


def test_rebuild_retains_hand_named_notes_and_rejects_copies(tmp_path):
    store = NoteStore(tmp_path)
    note = store.create("Original", "first")
    path = note.path.rename(store.notes_dir / "handwritten.md")
    assert store.id_at(path) == note.id
    copy = store.notes_dir / f"copy-{note.id}.md"
    copy.write_text(note.content.replace("first", "second"))

    store.uuid_index.rebuild()
    reopened = NoteStore(tmp_path)
    assert reopened.read(note.id).path == path
    assert reopened.id_at(copy) is None
    assert [s.path for s in reopened.list_all()] == [path]
    assert [e.path for e in reopened.get_parse_errors()] == [copy]


@pytest.mark.parametrize("discovery", ["id_at", "list", "none"])
def test_deleting_the_original_never_promotes_a_stale_copy(tmp_path, discovery):
    store = NoteStore(tmp_path)
    note = store.create("Original", "current")
    copy = store.notes_dir / "copy.md"
    stale = note.content.replace("current", "stale")
    copy.write_text(stale)
    if discovery == "id_at":
        assert store.id_at(copy) is None
    if discovery == "list":
        assert [summary.path for summary in store.list_all()] == [note.path]
    assert store.delete(note.id)

    for reader in (store, NoteStore(tmp_path)):
        with pytest.raises(NoteNotFoundError):
            reader.read(note.id)
        assert reader.id_at(copy) is None
        assert reader.list_all() == []
        assert [e.path for e in reader.get_parse_errors()] == [copy]
    with pytest.raises(FileExistsError):
        store.create("Duplicate", "body", note_id=note.id)
    assert copy.read_text() == stale


def test_rejected_copy_does_not_become_an_external_rename(tmp_path):
    store = NoteStore(tmp_path)
    note = store.create("Original", "current")
    copy = store.notes_dir / "copy.md"
    copy.write_text(note.content.replace("current", "stale"))
    assert store.id_at(copy) is None
    note.path.unlink()
    with pytest.raises(NoteNotFoundError):
        NoteStore(tmp_path).read(note.id)


def test_reader_during_delete_cannot_promote_a_copy_even_if_commit_fails(tmp_path):
    store = NoteStore(tmp_path)
    note = store.create("Original", "current")
    copy = store.notes_dir / "copy.md"
    copy.write_text(note.content.replace("current", "stale"))

    def fail_commit(path, title):
        with pytest.raises(NoteNotFoundError):
            NoteStore(tmp_path).read(note.id)
        raise OSError("commit failed")

    with pytest.raises(OSError, match="commit failed"):
        store.delete(note.id, after_delete=fail_commit)
    assert NoteStore(tmp_path).read(note.id) == note


def test_conflicting_imports_reserve_the_id_until_the_conflict_is_resolved(tmp_path):
    store = NoteStore(tmp_path)
    store.create("Seed", "populated index")
    note_id = uuid4()
    paths = [store.notes_dir / name for name in ("first.md", "second.md")]
    for path in paths:
        path.write_text(serialize_note(note_id, path.stem, "body"))
    with pytest.raises(NoteNotFoundError):
        store.read(note_id)
    with pytest.raises(FileExistsError):
        NoteStore(tmp_path).create("Third", "body", note_id=note_id)
    assert store.count() == 3
    paths[1].unlink()
    assert store.read(note_id).path == paths[0]


def test_indexed_mutations_do_not_rescan_for_duplicates(tmp_path, monkeypatch):
    store = NoteStore(tmp_path)
    store.create("Seed", "populated index")
    monkeypatch.setattr(store.uuid_index, "rebuild", lambda: pytest.fail("unexpected scan"))
    note = store.create("Test", "body")
    assert store.id_at(note.path) == note.id
    assert store.read(note.id) == note
    store.update(note.id, category="new")
    assert store.delete(note.id)


def test_external_rename_to_plain_filename_survives_unrelated_rebuild(tmp_path):
    store = NoteStore(tmp_path)
    note = store.create("Keep", "first")
    path = note.path.rename(store.notes_dir / "plain.md")
    removed = store.create("Gone", "second")
    removed.path.unlink()
    assert store.locate(removed.id) is None
    assert NoteStore(tmp_path).read(note.id).path == path


def test_direct_read_discovers_an_import_without_a_listing(tmp_path):
    store = NoteStore(tmp_path)
    store.create("Seed", "populated index")
    note_id = uuid4()
    path = store.notes_dir / "imported.md"
    path.write_text(serialize_note(note_id, "Imported", "body"))
    assert store.read(note_id).path == path
    assert NoteStore(tmp_path).get_note_path(note_id) == path


def test_finishing_old_scan_does_not_revert_a_newer_move(tmp_path):
    reader = NoteStore(tmp_path)
    reader.create("Seed", "ensure a populated index")
    note_id = uuid4()
    path = reader.notes_dir / "imported.md"
    path.write_text(serialize_note(note_id, "Imported", "first"))
    scan = reader.iter_all()
    assert next(parsed for parsed, _ in scan if parsed.id == note_id).path == path

    writer = NoteStore(tmp_path)
    assert writer.id_at(path) == note_id
    moved = writer.update(note_id, category="new")
    list(scan)

    assert NoteStore(tmp_path).get_note_path(note_id) == moved.path
    assert reader.get_note_path(note_id) == moved.path
    writer.delete(note_id)
    assert not reader.exists(note_id)


def test_only_one_store_can_claim_a_uuid(tmp_path):
    note_id = uuid4()
    ready = Barrier(2)

    def create(title):
        store = NoteStore(tmp_path)
        store.ensure_directories()
        ready.wait(timeout=5)
        try:
            return store.create(title, title, note_id=note_id)
        except FileExistsError:
            return None

    with ThreadPoolExecutor(max_workers=2) as pool:
        results = list(pool.map(create, ["First", "Second"]))

    store = NoteStore(tmp_path)
    assert [note for note in results if note] == [store.read(note_id)]
    assert store.count() == 1


def test_move_never_replaces_a_conflicting_file(tmp_path):
    store = NoteStore(tmp_path)
    note = store.create("Original", "first")
    destination = store.notes_dir / f"renamed-{note.id}.md"
    destination.write_text("unmerged changes")
    with pytest.raises(FileExistsError):
        store.update(note.id, title="Renamed")
    assert destination.read_text() == "unmerged changes"
    assert store.read(note.id) == note


def test_failed_move_does_not_leave_a_second_authoritative_file(tmp_path, monkeypatch):
    store = NoteStore(tmp_path)
    note = store.create("Original", "first")
    unlink = Path.unlink

    def fail_source(path, *args, **kwargs):
        if path == note.path:
            raise PermissionError("cannot unlink")
        return unlink(path, *args, **kwargs)

    monkeypatch.setattr(Path, "unlink", fail_source)
    with pytest.raises(PermissionError, match="cannot unlink"):
        store.update(note.id, category="elsewhere", content="second")
    assert list(store.notes_dir.rglob("*.md")) == [note.path]
    assert store.read(note.id) == note
