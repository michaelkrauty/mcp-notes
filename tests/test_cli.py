"""Offline tests for routing, operation dispatch and command-line I/O."""

import argparse
import asyncio
import importlib
import io
import json
import os
import resource
import subprocess
import sys
from functools import partial
from pathlib import Path
from types import SimpleNamespace
from unittest.mock import AsyncMock, MagicMock, Mock, create_autospec

import pytest
from vector_core.cli_utils import make_list_envelope
from vector_core.errors import ErrorCode, error_response

from mcp_notes import __version__, cli, singletons
from mcp_notes.cli_format import Printer
from mcp_notes.ops import Deps, categories, facts, glossary, health, integrity, notes, search, tags
from mcp_notes.storage.filesystem import NoteStore

ID = "00000000-0000-0000-0000-000000000001"
EMPTY = make_list_envelope([])


def run(capsys, *args):
    """Run a command. One that fails reports it on stdout with --json, and else on stderr."""
    code = cli.main(args)
    out, err = capsys.readouterr()
    if code and "--json" in args:
        assert set(json.loads(out)["error"]) >= {"code", "message"}
    elif code:
        assert not out
        assert err.startswith("Error: ") or "usage:" in err
    return code, out, err


@pytest.mark.parametrize(
    "args", [["--help"], ["--version"], ["skill"], ["skill", "--path"], ["skill", "--json"]]
)
def test_cold_paths(args):
    code = """
import sys
from mcp_notes import cli
assert cli.main(sys.argv[1:]) == 0
assert not {'mcp', 'qdrant_client', 'pydantic', 'asyncio'}.intersection(sys.modules)
assert not {'vector_core.settings', 'mcp_notes.settings'}.intersection(sys.modules)
"""
    subprocess.run([sys.executable, "-c", code, *args], check=True, capture_output=True)


def test_help_version_skill_and_empty(capsys):
    assert run(capsys)[0] == 2
    assert "Search" in run(capsys, "--help")[1]
    assert run(capsys, "tags", "ls", "--version")[1].strip() == f"notes {__version__}"
    text = run(capsys, "skill")[1]
    assert "name: notes" in text
    assert Path(run(capsys, "skill", "--path")[1].strip()).read_text() == text
    assert json.loads(run(capsys, "skill", "--json")[1])["skill"] == text


def test_skill_sanitizes_path_and_json(monkeypatch, capsys):
    monkeypatch.setattr(cli, "read_skill", lambda: ("café\ud800", "path\udcff"))
    assert run(capsys, "skill", "--path")[1] == "path\ufffd\n"
    assert json.loads(run(capsys, "skill", "--json")[1]) == {"skill": "café\ufffd"}
    assert json.loads(run(capsys, "skill", "--path", "--json")[1]) == {"path": "path\ufffd"}


def test_directory_override_before_settings(tmp_path):
    path = tmp_path / "notes"
    code = """
import sys
from mcp_notes import cli
assert cli.main(['--json', 'ls', '--dir', sys.argv[1]]) == 0
from mcp_notes.settings import settings
assert str(settings.dir) == sys.argv[1]
assert 'mcp' not in sys.modules
"""
    proc = subprocess.run(
        [sys.executable, "-c", code, str(path)], check=True, text=True, capture_output=True
    )
    assert json.loads(proc.stdout) == {"results": [], "truncated": False, "notes": []}
    assert path.is_dir()


@pytest.mark.parametrize(
    ("args", "expected"),
    [
        ("hello -n 2 world", "search -n 2 -- hello world"),
        ("-- status", "search -- status"),
        ("--dir search search a -t cat b", "--dir search search -t cat -- a b"),
        ("-t tags foo --json bar", "search -t tags --json -- foo bar"),
        ("search a -- -t b", "search -- a -t b"),
        ("--similar ID -n 2", "search --similar ID -n 2"),
        ("gloss public -n 2 interface", "gloss -n 2 -- public interface"),
        ("gloss -- set", "gloss -- set"),
        ("gloss --domain set x", "gloss --domain set -- x"),
        ("facts --subject add", "facts --subject add"),
        ("--dir notes ls", "--dir notes ls"),
        ("list -n 2", "ls -n 2"),
        ("-- list", "search -- list"),
        # Options before a lone ls do not make it a query
        ("-n 2 ls", "ls -n 2"),
        ("-q -t work list --files", "ls -q -t work --files"),
        ("--sort title list", "ls --sort title"),
        ("--sort created -n 2 ls", "ls --sort created -n 2"),
        ("--sort list title", "search --sort list -- title"),
        ("facts -n 2 ls", "facts-ls -n 2"),
        ("facts --subject ls", "facts --subject ls"),
        ("-q gloss --domain d list --json", "-q gloss-ls --domain d --json"),
        ("gloss --exact ls", "gloss --exact -- ls"),
        ("facts -n 2 -- ls", "facts -n 2 -- ls"),
        ("facts -n 2 ls files", "facts -n 2 -- ls files"),
        ("search -n 2 ls", "search -n 2 -- ls"),
        ("-n 2 -- ls", "search -n 2 -- ls"),
        ("help", "--help"),
        ("-q help", "-q --help"),
        ("gloss help", "gloss --help"),
        ("help me", "search -- help me"),
        ("gloss help desk", "gloss -- help desk"),
    ],
)
def test_route(args, expected):
    routed = [arg.replace(" ls", "-ls") for arg in cli.route_argv(args.split())]
    assert routed == expected.split()


def test_route_subcommand_after_global_options():
    args = "-q facts --dir add -v rm ID".split()
    assert cli.route_argv(args) == ["-q", "facts rm", "--dir", "add", "-v", "ID"]
    for group in ("tags", "cat", "gloss", "facts"):
        for word in ("ls", "list"):
            assert cli.route_argv([group, "-q", word, "-v"]) == [f"{group} ls", "-q", "-v"]
        assert cli.route_argv([group, "--", "ls"]) == [group, "--", "ls"]


@pytest.mark.parametrize(
    ("args", "kwargs"),
    [
        ("-t work status", {"query": "status", "tags": ["work"]}),
        ("-t work search foo", {"query": "search foo", "tags": ["work"]}),
        ("-n 5 index", {"query": "index", "limit": 5}),
        ("meeting -tag:archive", {"query": "meeting -tag:archive"}),
        ("-tag:archive status", {"query": "-tag:archive status"}),
        ("-qn 5 foo", {"query": "foo", "limit": 5}),
        ("search foo -qt work bar", {"query": "foo bar", "tags": ["work"]}),
        ("-qn5 index", {"query": "index", "limit": 5}),
    ],
)
def test_implicit_search_options(monkeypatch, capsys, args, kwargs):
    op = AsyncMock(return_value=EMPTY)
    monkeypatch.setattr(search, "search_notes", op)
    code, out, _ = run(capsys, *args.split(), "--json")
    assert (code, json.loads(out)) == (0, EMPTY)
    op.assert_awaited_once_with(**kwargs)


@pytest.mark.parametrize(
    "args",
    [
        "--js ls",
        "ls --lim 4",
        "facts --sub test",
        "tags rename a b --app",
        "tags merge one",
        "cat mv old",
        "search",
        "hello -n",
        "x -n 0",
        "x --after not-a-date",
        "x --before 2024-02-30",
        "x after:2024-02-30",
        "ls words",
        "facts ls words",
        "gloss ls words",
        "tags words",
        "show",
        "rm",
        f"show {ID} -n 2",
        f"show {ID} not-an-id",
        "rm not-an-id",
        "new a -F - --content b",
        "edit a -t t --clear-tags",
        "edit not-an-id -t t",
        "gloss --exact",
        "gloss a --exact -n 2",
        "gloss set a --alias b --clear-aliases",
        "gloss set term",
        "gloss set term expansion",
        "gloss set term e d --definition d",
        "facts edit id",
        "facts add s p",
        "facts add -F - --context c",
        "facts add s p o -F -",
        "facts q --entity-type t",
        "facts --entity e --entity-type t --subject-type t",
        "facts --max-depth 2",
        "facts q --subject s",
        "facts --to e",
        "facts --min-confidence 2",
        "facts verify id --stale",
        "facts verify --revalidate",
        "facts verify --revalidate -n 2 --source-type note",
        "facts verify id --revalidate --source-type note",
        "facts verify --source-type note",
        "facts verify --revalidate --source-type web",
        "facts add s p o --source-type web",
        "facts verify --stale active",
        "--similar id query",
        "search -n 2",
        "-n 2 --files",
    ],
)
def test_invalid_usage(args, capsys):
    assert run(capsys, *args.split())[0] == 2
    code, out, err = run(capsys, "--json", *args.split())
    assert (code, err) == (2, "")
    assert json.loads(out)["error"]["code"] in ("invalid_input", "invalid_uuid")


@pytest.mark.parametrize(
    ("batch", "message"),
    [
        ("[]", "Provide at least one fact"),
        ("{}", "batch must be a JSON array of facts"),
        ("[1]", "row 0: A fact must be an object"),
    ],
)
def test_batch_without_a_fact_is_invalid(monkeypatch, capsys, batch, message):
    for flags in ([], ["--json"]):
        monkeypatch.setattr(sys, "stdin", io.StringIO(batch))
        code, out, err = run(capsys, "facts", "add", "-F", "-", *flags)
        assert code == 2
        assert message in (json.loads(out)["error"]["message"] if flags else err)


def test_blank_id_does_not_widen_a_revalidation(monkeypatch, capsys):
    """Without the ID, this would mark the note sources of every fact as current."""
    monkeypatch.setattr(
        integrity, "prepare_collection_mutation", Mock(side_effect=AssertionError("not checked"))
    )
    for args in (["--source-id", "", "--source-type", "note"], ["--source-id", " "], [""]):
        code, out, _ = run(capsys, "facts", "verify", "--revalidate", *args, "--json")
        assert code == 2
        assert json.loads(out)["error"]["code"] == "invalid_input"


def test_invalid_cli_input_never_starts_backend(monkeypatch, capsys, tmp_path):
    execute = AsyncMock()
    monkeypatch.setattr(cli, "_execute", execute)
    path = tmp_path / "missing"
    for blank in ("", " \t"):
        assert run(capsys, "--dir", blank, "ls")[0] == 2
    assert run(capsys, "new", "title", "-F", str(path))[0] == 2
    path.write_bytes(b"\xff")
    assert run(capsys, "edit", "id", "-F", str(path))[0] == 2
    monkeypatch.setattr(sys, "stdin", io.StringIO("[invalid"))
    assert run(capsys, "facts", "add", "-F", "-")[0] == 2
    for command in (("gloss", "set"), ("facts", "edit")):
        assert run(capsys, *command, "id")[0] == 2
    execute.assert_not_called()


def test_global_options_accumulate(monkeypatch, capsys):
    log = Mock()
    monkeypatch.setattr(cli, "_configure_logging", log)
    op = AsyncMock(return_value={})
    monkeypatch.setattr(facts, "add_fact", op)
    code, out, _ = run(capsys, "-v", "--json", "facts", "-q", "-v", "add", *"s p o -vv".split())
    assert code == 0 and json.loads(out) == {}
    log.assert_called_once_with(4, True)
    op.assert_awaited_once_with(subject="s", predicate="p", object="o")


def test_intermixed_search_strict_json(monkeypatch, capsys):
    found = {"title": "a\ud800b", "score": float("nan"), "extra": [float("inf"), -float("inf")]}
    op = AsyncMock(return_value=make_list_envelope([found], notes=["keywords only"]))
    monkeypatch.setattr(search, "search_notes", op)
    code, out, err = run(capsys, "meeting", "-t", "one", "notes", "-t", "two", "--json")
    assert (code, err) == (0, "")
    assert json.loads(out) == {
        "results": [{"title": "a\ufffdb", "score": None, "extra": [None, None]}],
        "truncated": False,
        "notes": ["keywords only"],
    }
    op.assert_awaited_once_with(query="meeting notes", tags=["one", "two"])


HIT = {
    "id": "123",
    "title": "No\033[31mtes",
    "path": "/notes/a.md",
    "category": "work",
    "tags": ["one", "two"],
    "excerpt": "Body\nsecond line",
    "score": 0.5,
}


def test_search_text(monkeypatch, capsys):
    result = make_list_envelope([HIT], truncated=True, notes=["keywords only"])
    monkeypatch.setattr(search, "search_notes", AsyncMock(return_value=result))
    code, out, err = run(capsys, "several words", "--no-color")
    assert (code, out) == (
        0,
        "0.500  Notes  123\n  work #one #two\n  /notes/a.md\n  Body\n  second line\n",
    )
    # A search always leaves something out, so only its notes are worth a line.
    assert err == "Note: keywords only\n"
    assert run(capsys, "several words", "-q")[2] == ""


def test_text_nullable_fields_and_empty_tag_name(capsys):
    printer = Printer(no_color=True)
    printer.emit({"title": "Title", "id": "id", "tags": None, "content": None, "excerpt": "body"})
    printer.emit({"name": "", "path": "ignored", "count": 1})
    assert capsys.readouterr().out == "Title  id\n  body\n    1  \n"


def test_text_of_entries_and_facts(capsys):
    """Every field that has something to say is there, and an ID to refer to the item."""
    entry = {
        "id": "id",
        "term": "API",
        "expansion": "Interface",
        "definition": "Meaning",
        "domain": "software",
        "aliases": ["port", "socket"],
        "score": 0.25,
    }
    fact = {
        "id": "id",
        "subject": "Ada",
        "subject_type": "person",
        "predicate": "works_at",
        "object": "Lab",
        "object_type": "entity",
        "context": "as engineer",
        "confidence": 0.5,
        "valid_from": "2024-01-01",
        "valid_to": None,
        "sources": [
            {"source_type": "note", "source_id": "note-id", "location": "p. 3", "status": "active"},
            {"source_type": "document", "source_path": "a.pdf", "status": "modified"},
        ],
    }
    neighbor = {"id": "id", "entity": "Lab", "type": "place", "predicate": "in"}
    printer = Printer(no_color=True)
    printer.emit(make_list_envelope([entry, fact]))
    printer.emit({**neighbor, "direction": "incoming"})
    printer.emit({"entities": ["Ada", "Lab"], "path": [{**fact, "sources": []}], "length": 1})
    assert (
        capsys.readouterr().out
        == """\
0.250  API  id
  Interface [software]
  Meaning
  also: port, socket
Ada (person) works_at Lab  id
  as engineer
  from 2024-01-01 confidence 0.5
  source: note note-id p. 3
  source: document a.pdf (modified)
<- in Lab (place)  id
Ada - Lab
  Ada (person) works_at Lab  id
    as engineer
    from 2024-01-01 confidence 0.5
"""
    )


def test_color_is_added_only_after_the_text_is_cleaned(monkeypatch, capsys):
    monkeypatch.setattr(sys.stdout, "isatty", lambda: True)
    monkeypatch.delenv("NO_COLOR", raising=False)
    Printer().emit({"title": "a\033[31mb\x07", "id": "id"})
    assert capsys.readouterr().out == "\033[1mab\033[0m  id\n"


@pytest.mark.parametrize(
    "metadata", ["-t reviewed", "--title new", "-c work", "--clear-tags", "--clear-category"]
)
def test_metadata_edit_leaves_stdin_and_content_alone(monkeypatch, capsys, metadata):
    stdin = Mock(isatty=Mock(return_value=False), read=Mock(return_value="unrelated input"))
    op = AsyncMock(return_value={})
    monkeypatch.setattr(sys, "stdin", stdin)
    monkeypatch.setattr(notes, "update_note", op)
    assert run(capsys, "edit", ID, *metadata.split())[0] == 0
    stdin.read.assert_not_called()
    assert "content" not in op.await_args.kwargs


@pytest.mark.parametrize(
    ("args", "module", "name", "text", "kwargs"),
    [
        ("new Title", notes, "create_note", "body", {"title": "Title", "content": "body"}),
        (f"edit {ID} -F -", notes, "update_note", "new", {"note_id": ID, "content": "new"}),
        (f"edit {ID}", notes, "update_note", "pipe", {"note_id": ID, "content": "pipe"}),
        (
            f"edit {ID} -t reviewed -F -",
            notes,
            "update_note",
            "pipe",
            {"note_id": ID, "content": "pipe", "tags": ["reviewed"]},
        ),
        ("facts add -F -", facts, "add_facts_batch", "[{}]", {"facts": [{}]}),
    ],
)
def test_stdin_before_event_loop(monkeypatch, capsys, args, module, name, text, kwargs):
    class Input(io.StringIO):
        def read(self):
            with pytest.raises(RuntimeError, match="no running event loop"):
                asyncio.get_running_loop()
            return super().read()

    op = AsyncMock(return_value={})
    monkeypatch.setattr(module, name, op)
    monkeypatch.setattr(sys, "stdin", Input(text))
    assert run(capsys, *args.split())[0] == 0
    op.assert_awaited_once_with(**kwargs)
    monkeypatch.setattr(
        sys,
        "stdin",
        Mock(read=Mock(side_effect=KeyboardInterrupt), isatty=Mock(return_value=False)),
    )
    assert run(capsys, *args.split())[0] == 130


def test_file_input_and_explicit_clears(monkeypatch, capsys, tmp_path):
    path = tmp_path / "content"
    path.write_text("new body")
    update = AsyncMock(return_value={})
    monkeypatch.setattr(notes, "update_note", update)
    assert run(capsys, "edit", ID, "--clear-category", "--clear-tags", "-F", str(path))[0] == 0
    update.assert_awaited_once_with(note_id=ID, category="", tags=[], content="new body")
    monkeypatch.setattr(glossary, "set_glossary_entry", update)
    assert run(capsys, "gloss", "set", "term", "--clear-domain", "--clear-aliases")[0] == 0
    update.assert_awaited_with(term_or_id="term", domain=None, aliases=None)
    path.write_text('[{"subject": "s"}]')
    monkeypatch.setattr(facts, "add_facts_batch", update)
    assert run(capsys, "facts", "add", "-F", str(path))[0] == 0
    update.assert_awaited_with(facts=[{"subject": "s"}])


@pytest.mark.parametrize(
    ("args", "module", "name"),
    [
        ("tags rename OLD new", tags, "merge_tags"),
        ("tags merge OLD other --into new", tags, "merge_tags"),
        ("cat mv Work new", categories, "move_category"),
    ],
)
def test_bulk_preview_then_apply(monkeypatch, capsys, args, module, name):
    store = MagicMock()
    store.list_all.return_value = [
        SimpleNamespace(id="1", title="Hit", tags=["old"], category="work/child"),
        SimpleNamespace(id="2", title="Miss", tags=["unrelated"], category="work-related"),
    ]
    indexer = MagicMock(index_all=AsyncMock())
    getter = AsyncMock(return_value=indexer)
    git = Mock()
    deps = Deps(get_store=lambda: store, get_git=git, get_indexer=getter, mutation_indexer=getter)
    operation = getattr(module, name)
    monkeypatch.setattr(module, name, lambda **kw: operation(**kw, deps=deps))
    command = ["--json", *args.split()]
    code, out, _ = run(capsys, *command)
    assert code == 0 and json.loads(out) == {
        "dry_run": True,
        "affected_count": 1,
        "affected_notes": [{"id": "1", "title": "Hit"}],
    }
    store.update.assert_not_called()
    git.assert_not_called()
    getter.assert_not_awaited()
    code, out, _ = run(capsys, *command, "--apply")
    assert code == 0 and json.loads(out) == {"updated_count": 1}
    assert store.update.call_args.kwargs["note_id"] == "1"
    indexer.index_all.assert_awaited_once()


@pytest.mark.parametrize(
    ("response", "status"),
    [
        (error_response(ErrorCode.NOTE_NOT_FOUND, "missing"), 1),
        (error_response(ErrorCode.INVALID_UUID, "bad id"), 2),
        (RuntimeError("backend failed"), 1),
        (ValueError("malformed stored note"), 1),
        (KeyboardInterrupt(), 130),
    ],
)
def test_failure_and_cleanup(monkeypatch, capsys, response, status):
    op = AsyncMock(return_value=response)
    if isinstance(response, BaseException):
        op.side_effect = response
    monkeypatch.setattr(search, "search_notes", op)
    cleanup, sync = AsyncMock(), Mock()
    monkeypatch.setattr(singletons, "cleanup_async_resources", cleanup)
    monkeypatch.setattr(singletons, "cleanup_sync_resources", sync)
    assert run(capsys, "some", "text")[0] == status
    cleanup.assert_awaited_once()
    sync.assert_called_once()
    code, out, err = run(capsys, "--json", "some", "text")
    assert (code, err) == (status, "")
    expected = {
        "missing": "note_not_found",
        "bad id": "invalid_uuid",
        "backend failed": "internal_error",
        "malformed stored note": "internal_error",
        "interrupted": "interrupted",
    }
    error = json.loads(out)["error"]
    assert error["code"] == expected[error["message"]]


def test_show_failure_does_not_print_partial_result(monkeypatch, capsys):
    store = Mock(read=Mock(return_value=Mock(model_dump=lambda mode: {"id": "id"})))
    read = partial(notes.read_notes, deps=Deps(get_store=lambda: store))
    monkeypatch.setattr(notes, "read_notes", read)
    monkeypatch.setattr(notes, "get_note_links", AsyncMock(side_effect=RuntimeError))
    code, out, _ = run(capsys, "show", ID, "--links", "--json")
    assert (code, json.loads(out)["error"]["message"]) == (1, "RuntimeError")


@pytest.mark.parametrize("force", [False, True])
def test_index_is_explicit(monkeypatch, capsys, force):
    op = AsyncMock(return_value={"index_healthy": True})
    monkeypatch.setattr(health, "index_notes", op)
    monkeypatch.setattr(search, "list_notes", AsyncMock(return_value=EMPTY))
    assert run(capsys, "ls")[0] == 0
    op.assert_not_awaited()
    assert run(capsys, "index", *(["--force"] if force else []))[0] == 0
    op.assert_awaited_once_with(force=force)


@pytest.mark.parametrize(
    ("command", "target", "kwargs"),
    [
        ("tags", "tags.list_tags", {}),
        ("tags ls", "tags.list_tags", {}),
        ("cat", "categories.list_categories", {}),
        ("cat ls", "categories.list_categories", {}),
        ("cat list", "categories.list_categories", {}),
        ("tags list", "tags.list_tags", {}),
        ("list -n 2 --files", "search.list_notes", {"limit": 2}),
        ("rm id", "notes.delete_notes", {"targets": ["id"]}),
        ("rm id other", "notes.delete_notes", {"targets": ["id", "other"]}),
        (
            f"restore {ID} rev",
            "versioning.restore_note_version",
            {"note_id": ID, "version_id": "rev"},
        ),
        (f"--similar {ID} -n 3", "search.search_notes", {"similar_to": ID, "limit": 3}),
        # Filters are enough, as for the tool
        ("search --after 2024-01-01", "search.search_notes", {"after": "2024-01-01"}),
        ("--before 2024-01-01 -n 3", "search.search_notes", {"before": "2024-01-01", "limit": 3}),
        ("search -t work --tag plan", "search.search_notes", {"tags": ["work", "plan"]}),
        ("-c work/projects", "search.search_notes", {"category": "work/projects"}),
        (
            "a -c work --after 2024-01-01 --before 2024-02-01",
            "search.search_notes",
            {"query": "a", "category": "work", "after": "2024-01-01", "before": "2024-02-01"},
        ),
        ("status", "health.get_status", {}),
        (
            "show id other --links --history -n 3",
            "notes.read_notes",
            {
                "targets": ["id", "other"],
                "include_links": True,
                "include_history": True,
                "history_limit": 3,
            },
        ),
        ("gloss", "glossary.query_glossary", {}),
        ("gloss ls", "glossary.query_glossary", {}),
        ("gloss list -n 2", "glossary.query_glossary", {"limit": 2}),
        ("gloss --domain d", "glossary.query_glossary", {"domain": "d"}),
        ("gloss public api", "glossary.query_glossary", {"query": "public api"}),
        ("gloss --exact public api", "glossary.query_glossary", {"term": "public api"}),
        ("gloss -- set", "glossary.query_glossary", {"query": "set"}),
        ("gloss rm t", "glossary.delete_glossary_entry", {"term_or_id": "t"}),
        (
            "gloss set t e d --alias a",
            "glossary.set_glossary_entry",
            {"term_or_id": "t", "expansion": "e", "definition": "d", "aliases": ["a"]},
        ),
        (
            "gloss set t --term u --definition d",
            "glossary.set_glossary_entry",
            {"term_or_id": "t", "term": "u", "definition": "d"},
        ),
        ("facts", "facts.find_facts", {}),
        ("facts ls", "facts.find_facts", {}),
        ("facts list --subject s -n 2", "facts.find_facts", {"subject": "s", "limit": 2}),
        ("facts --entity e -n 2", "facts.find_facts", {"entity": "e", "limit": 2}),
        ("facts some query -n 2", "facts.find_facts", {"query": "some query", "limit": 2}),
        ("facts -- add", "facts.find_facts", {"query": "add"}),
        (
            "facts --subject s --min-confidence 0.5",
            "facts.find_facts",
            {"subject": "s", "min_confidence": 0.5},
        ),
        (
            "facts --entity e --entity-type t",
            "facts.find_facts",
            {"entity": "e", "subject_type": "t"},
        ),
        ("facts --neighbors e", "facts.find_facts", {"neighbors_of": "e"}),
        (
            "facts --from a --to b --max-depth 2",
            "facts.find_facts",
            {"connect_from": "a", "connect_to": "b", "max_depth": 2},
        ),
        (
            "facts add s p o --context text",
            "facts.add_fact",
            {"subject": "s", "predicate": "p", "object": "o", "context": "text"},
        ),
        (
            "facts edit id --confidence 0.5",
            "facts.update_fact",
            {"fact_id": "id", "confidence": 0.5},
        ),
        ("facts rm id", "facts.delete_fact", {"fact_id": "id"}),
        ("facts verify", "integrity.verify_facts", {}),
        ("facts verify id", "integrity.verify_facts", {"fact_id": "id"}),
        (
            "facts verify --stale modified -n 2",
            "integrity.verify_facts",
            {"status": "modified", "limit": 2},
        ),
        (
            "facts verify --revalidate --source-type note",
            "integrity.revalidate_fact_sources",
            {"source_type": "note"},
        ),
        (
            "facts verify id --revalidate",
            "integrity.revalidate_fact_sources",
            {"fact_id": "id"},
        ),
    ],
)
def test_dispatch(monkeypatch, capsys, command, target, kwargs):
    module, name = target.split(".")
    ops = importlib.import_module(f"mcp_notes.ops.{module}")
    mock = create_autospec(getattr(ops, name), return_value=EMPTY)
    monkeypatch.setattr(ops, name, mock)
    code, out, _ = run(capsys, "--json", *command.split())
    assert (code, json.loads(out)) == (0, EMPTY)
    mock.assert_awaited_once_with(**kwargs)


@pytest.mark.parametrize("command", ["similar", "integrity", "report"])
def test_removed_commands_are_search_words(command):
    assert cli.route_argv([command, "x"]) == ["search", "--", command, "x"]
    assert command not in cli.COMMANDS


def test_missing_mcp_is_usage_error():
    proc = subprocess.run(
        [
            sys.executable,
            "-c",
            "import sys; sys.modules['mcp'] = None; "
            "from mcp_notes.cli import main; sys.exit(main(['mcp']))",
        ],
        check=False,
        capture_output=True,
        text=True,
    )
    assert proc.returncode == 2 and not proc.stdout and "MCP" in proc.stderr


def parsers(parser):
    """Every parser of a command, itself included."""
    yield parser
    for action in parser._actions:
        if isinstance(action, argparse._SubParsersAction):
            for child in action.choices.values():
                yield from parsers(child)


def test_everything_has_help():
    found = list(parsers(cli.build_parser()))
    assert len(found) == 1 + len(cli._COMMANDS)
    for parser in found:
        assert parser.description, parser.prog
        for action in parser._actions:
            if not isinstance(action, argparse._SubParsersAction):
                assert action.help, (parser.prog, action.dest)
        dates = [a for a in parser._actions if a.dest in ("after", "before") or "valid" in a.dest]
        assert all(a.metavar == "YYYY-MM-DD" for a in dates if a.dest != "revalidate")


def test_group_help_lists_its_subcommands(capsys):
    assert "facts verify  Find facts with stale sources" in run(capsys, "facts", "help")[1]
    assert run(capsys, "help")[1] == run(capsys, "--help")[1]


@pytest.mark.parametrize("arguments", [["new", "Title"], ["edit", ID, "-F", "-"], ["edit", ID]])
@pytest.mark.parametrize("text", ["", " \n"])
def test_empty_input_is_not_an_empty_note(monkeypatch, capsys, arguments, text):
    """As from /dev/null, which a script leaves as stdin."""
    create, update = AsyncMock(return_value={}), AsyncMock(return_value={})
    monkeypatch.setattr(notes, "create_note", create)
    monkeypatch.setattr(notes, "update_note", update)
    monkeypatch.setattr(sys, "stdin", io.StringIO(text))
    code, _, err = run(capsys, *arguments)
    assert code == 2 and "--content" in err
    monkeypatch.setattr(sys, "stdin", None)
    assert run(capsys, *arguments[:2])[0] == 2
    create.assert_not_awaited()
    update.assert_not_awaited()
    assert run(capsys, *arguments[:2], "--content", "")[0] == 0
    assert (create.await_args or update.await_args).kwargs["content"] == ""


@pytest.fixture
def stored(monkeypatch, tmp_path):
    """Two notes that the read operations find."""
    store = NoteStore(tmp_path)
    store.ensure_directories()
    created = [store.create(title, f"{title} body", tags=["tag"]) for title in ("One", "Two")]
    deps = Deps(get_store=lambda: store)
    for module, name in ((search, "list_notes"), (notes, "read_notes"), (notes, "resolve_note")):
        monkeypatch.setattr(module, name, partial(getattr(module, name), deps=deps))
    return created


def test_files_prints_paths_only(monkeypatch, capsys, stored):
    one, two = (str(note.path) for note in stored)
    assert run(capsys, "ls", "--files", "--sort", "title")[:2] == (0, f"{one}\n{two}\n")
    code, out, err = run(capsys, "ls", "--files", "--sort", "title", "-n", "1")
    assert (code, out) == (0, f"{one}\n")
    assert err == "Note: showing only the first 1 results; use -n for more\n"
    assert not run(capsys, "ls", "-n", "1", "-q")[2]
    out = run(capsys, "ls", "--files", "--json", "--sort", "title", "-n", "1")[1]
    assert json.loads(out) == {"results": [one], "truncated": True, "notes": []}

    # The operation must count files before the limit, not the printer afterwards.
    op = AsyncMock(return_value=make_list_envelope([two, one], truncated=True))
    monkeypatch.setattr(search, "search_notes", op)
    code, out, err = run(capsys, "some", "words", "--files", "-n", "2")
    assert (code, out, err) == (0, f"{two}\n{one}\n", "")
    op.assert_awaited_once_with(query="some words", files=True, limit=2)
    # Inline filters alone list matches, just like the corresponding options.
    for args in (("tag:work",), ("-t", "work")):
        code, _, err = run(capsys, *args, "--files", "-n", "2")
        assert code == 0 and "showing only the first 2 results" in err


def test_show_one_or_several_notes(capsys, stored):
    one, two = stored
    single = json.loads(run(capsys, "show", str(one.path), "--json")[1])
    assert (single["id"], single["path"]) == (str(one.id), str(one.path))
    several = json.loads(run(capsys, "show", str(one.id), str(two.path), "--json")[1])
    assert several["results"][0] == single
    assert [note["title"] for note in several["results"]] == ["One", "Two"]
    code, out, _ = run(capsys, "show", str(one.id), str(two.id))
    assert code == 0
    assert out.index("One body") < out.index("\n\nTwo  ") < out.index("Two body")
    code, out, _ = run(capsys, "show", str(one.id), ID, "--json")
    assert (code, json.loads(out)["error"]["code"]) == (1, "note_not_found")


def test_note_commands_accept_a_path(monkeypatch, capsys, stored):
    one = stored[0]
    op = AsyncMock(return_value={})
    monkeypatch.setattr(notes, "update_note", op)
    assert run(capsys, "edit", str(one.path), "--title", "New")[0] == 0
    op.assert_awaited_once_with(note_id=str(one.id), title="New")
    op = AsyncMock(return_value=EMPTY)
    monkeypatch.setattr(search, "search_notes", op)
    assert run(capsys, "--similar", str(one.path))[0] == 0
    op.assert_awaited_once_with(similar_to=str(one.id))


@pytest.mark.parametrize(
    ("command", "suggestion"),
    [
        ("statsu", "status"),
        ("facts verfy", "facts verify"),
        ("gloss st", "gloss set"),
        ("-q statsu", None),
        ("search statsu", None),
        ("-- statsu", None),
        ("release", None),
        ("statsu report", None),
        ("facts", None),
    ],
)
def test_lone_word_that_looks_like_a_command(monkeypatch, capsys, command, suggestion):
    """It is searched for all the same."""
    for module, name in (
        (search, "search_notes"),
        (facts, "find_facts"),
        (glossary, "query_glossary"),
    ):
        op = AsyncMock(return_value=make_list_envelope([HIT]))
        monkeypatch.setattr(module, name, op)
    code, out, err = run(capsys, *command.split())
    assert code == 0 and "Notes" in out
    assert err == (f"Note: did you mean 'notes {suggestion}'?\n" if suggestion else "")


@pytest.mark.parametrize(
    ("command", "suggestion"),
    [
        ("edti ID --title New", "edit"),
        ("tgas rename old new --apply", "tags"),
        ("tags renam old new", "tags rename"),
        ("facts verfy --stale", "facts verify"),
    ],
)
def test_unusable_command_suggests_the_right_one(capsys, command, suggestion):
    code, _, err = run(capsys, *command.split())
    assert code == 2 and err.endswith(f"; did you mean 'notes {suggestion}'?\n")
    message = json.loads(run(capsys, *command.split(), "--json")[1])["error"]["message"]
    assert message.endswith(f"did you mean 'notes {suggestion}'?")


def test_partly_failed_batch_prints_its_result(monkeypatch, capsys, tmp_path):
    result = {
        "added": 1,
        "duplicates": 0,
        "results": [{"index": 0, "id": "new", "status": "added"}],
        "errors": [{"index": 1, "error": "subject cannot be empty"}],
    }
    monkeypatch.setattr(facts, "add_facts_batch", AsyncMock(return_value=result))
    path = tmp_path / "facts.json"
    path.write_text("[{}, {}]")
    assert cli.main(["facts", "add", "-F", str(path)]) == 1
    out, err = capsys.readouterr()
    assert "added: 1" in out and "subject cannot be empty" in out
    assert err == "Error: 1 of 2 facts were not added\n"
    assert cli.main(["facts", "add", "-F", str(path), "--json"]) == 1
    out, err = capsys.readouterr()
    assert json.loads(out) == result
    assert err == "Error: 1 of 2 facts were not added\n"

    failure = error_response(ErrorCode.INVALID_INPUT, "row 0: bad", details={"errors": [1]})
    monkeypatch.setattr(facts, "add_facts_batch", AsyncMock(return_value=failure))
    code, out, _ = run(capsys, "facts", "add", "-F", str(path), "--json")
    assert (code, json.loads(out)) == (
        2,
        {"error": {"code": "invalid_input", "message": "row 0: bad", "details": {"errors": [1]}}},
    )


def test_incomplete_index_prints_its_result(monkeypatch, capsys):
    result = {"facts": {"failed": 1}, "index_healthy": False}
    monkeypatch.setattr(health, "index_notes", AsyncMock(return_value=result))
    assert cli.main(["index", "--json"]) == 1
    out, err = capsys.readouterr()
    assert json.loads(out) == result
    assert err.startswith("Error: indexing is incomplete")


def notes_process(*args, code="", **options):
    """Run the CLI in a process of its own, followed by some code."""
    script = f"import sys\nfrom mcp_notes import cli\nstatus = cli.main(sys.argv[1:])\n{code}\n"
    script += "sys.exit(status)"
    return subprocess.run([sys.executable, "-c", script, *args], check=False, text=True, **options)


@pytest.mark.parametrize("args", [["skill"], ["--help"], ["ls"]])
def test_closed_pipe_ends_quietly(tmp_path, args):
    NoteStore(tmp_path).create("One", "body")
    reader, writer = os.pipe()
    os.close(reader)
    try:
        proc = notes_process(*args, "--dir", str(tmp_path), stdout=writer, stderr=subprocess.PIPE)
    finally:
        os.close(writer)
    assert (proc.returncode, proc.stderr) == (0, "")


def test_wrong_setting_is_reported_as_such(tmp_path):
    env = {**os.environ, "NOTES_GIT_ENABLED": "perhaps"}
    proc = notes_process("ls", "--json", "--dir", str(tmp_path), env=env, capture_output=True)
    assert (proc.returncode, proc.stderr) == (2, "")
    error = json.loads(proc.stdout)["error"]
    assert error["code"] == "config_error" and "git_enabled" in error["message"]


@pytest.mark.parametrize(
    "command", ["ls", "list --files", "show", "tags", "cat ls", "gloss ls", "facts ls", "edit"]
)
def test_reading_commands_load_no_backend(tmp_path, command):
    """They took over a second to import what they do not use."""
    note = NoteStore(tmp_path).create("One", "body")
    unused = ("qdrant_client", "numpy", "httpx", "grpc", "git", "mcp")
    code = f"assert not [name for name in {unused} if name in sys.modules]"
    args = command.split()
    if command == "show":
        args.append(str(note.id))
    expected = 0
    if command == "edit":
        # A mistake is found before anything is loaded for the change.
        args, expected = ["edit", str(note.id), "--title", " "], 2
    proc = notes_process(*args, "--dir", str(tmp_path), code=code, capture_output=True)
    assert proc.returncode == expected, proc.stderr


def test_listing_notes_costs_less_than_importing_a_backend(tmp_path):
    def cpu_time(*command):
        before = resource.getrusage(resource.RUSAGE_CHILDREN)
        subprocess.run([sys.executable, *command], check=True, capture_output=True)
        after = resource.getrusage(resource.RUSAGE_CHILDREN)
        return after.ru_utime + after.ru_stime - before.ru_utime - before.ru_stime

    NoteStore(tmp_path).create("One", "body")
    backend = min(cpu_time("-c", "import qdrant_client") for _ in range(2))
    listing = min(cpu_time("-m", "mcp_notes.cli", "ls", "--dir", str(tmp_path)) for _ in range(3))
    assert listing < backend
