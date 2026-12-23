"""Offline tests for routing, operation dispatch and command-line I/O."""

import asyncio
import importlib
import io
import json
import subprocess
import sys
from functools import partial
from pathlib import Path
from types import SimpleNamespace
from unittest.mock import AsyncMock, MagicMock, Mock, create_autospec
from uuid import UUID

import pytest
from vector_core.errors import ErrorCode, error_response

from mcp_notes import __version__, cli, singletons
from mcp_notes.cli_format import Printer
from mcp_notes.ops import Deps, categories, facts, glossary, health, notes, search, tags


def run(capsys, *args):
    code = cli.main(args)
    out, err = capsys.readouterr()
    if code:
        assert not out
        assert "notes: error:" in err or "usage:" in err
    return code, out, err


@pytest.mark.parametrize(
    "args", [["--help"], ["--version"], ["skill"], ["skill", "--path"], ["skill", "--json"]]
)
def test_cold_paths(args):
    code = """
import sys
from mcp_notes import cli
assert cli.main(sys.argv[1:]) == 0
assert not {'mcp', 'qdrant_client', 'vector_core'}.intersection(sys.modules)
assert 'mcp_notes.settings' not in sys.modules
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
    assert run(capsys, "skill", "--json")[1] == '{"skill": "café\ufffd"}\n'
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
    assert json.loads(proc.stdout) == []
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
        ("--dir notes tags ls", "--dir notes tags ls"),
    ],
)
def test_route(args, expected):
    assert cli.route_argv(args.split()) == expected.split()


def test_route_subcommand_after_global_options():
    args = "-q facts --dir add -v rm ID".split()
    assert cli.route_argv(args) == ["-q", "facts rm", "--dir", "add", "-v", "ID"]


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
    op = AsyncMock(return_value=[])
    monkeypatch.setattr(search, "search_notes", op)
    assert run(capsys, *args.split(), "--json")[:2] == (0, "[]\n")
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
        "show ID -n 2",
        "new a -F - --content b",
        "edit a -t t --clear-tags",
        "gloss --exact",
        "gloss set a --alias b --clear-aliases",
        "gloss set term",
        "gloss set term expansion",
        "gloss set term e d --definition d",
        "facts edit id",
        "facts add s p",
        "facts add -F - --context c",
        "facts add s p o -F -",
        "facts --entity e -n 2",
        "facts q --entity-type t",
        "facts --entity e --entity-type t --subject-type t",
        "facts --max-depth 2",
        "facts q --subject s",
        "facts --to e",
        "facts verify id --stale",
        "facts verify id --revalidate",
        "facts verify --source-type note",
        "facts verify --stale active",
        "--similar id query",
        "search -t work",
    ],
)
def test_invalid_usage(args, capsys):
    assert run(capsys, *args.split())[0] == 2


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
    op = AsyncMock(return_value=[])
    monkeypatch.setattr(facts, "add_fact", op)
    code, out, _ = run(capsys, "-v", "--json", "facts", "-q", "-v", "add", *"s p o -vv".split())
    assert code == 0 and json.loads(out) == []
    log.assert_called_once_with(4, True)
    op.assert_awaited_once_with(subject="s", predicate="p", object="o")


def test_intermixed_search_strict_json(monkeypatch, capsys):
    op = AsyncMock(
        return_value=[
            {
                "title": "a\ud800b",
                "score": float("nan"),
                "extra": [float("inf"), -float("inf")],
                "degraded": True,
            }
        ]
    )
    monkeypatch.setattr(search, "search_notes", op)
    code, out, err = run(capsys, "meeting", "-t", "one", "notes", "-t", "two", "--json")
    assert code == 0 and "keyword" in err
    assert json.loads(out) == [
        {"title": "a\ufffdb", "score": None, "extra": [None, None], "degraded": True}
    ]
    op.assert_awaited_once_with(query="meeting notes", tags=["one", "two"])
    assert not run(capsys, "--json", "-q", "text")[2]


def test_search_text(monkeypatch, capsys):
    hit = {"note": {"id": "123", "title": "Notes", "excerpt": "Body"}, "score": 0.5}
    monkeypatch.setattr(search, "search_notes", AsyncMock(return_value=[hit]))
    code, out, _ = run(capsys, "text", "--no-color")
    assert code == 0 and "Notes  123" in out and "Body" in out and "\033" not in out


def test_text_nullable_fields_and_empty_tag_name(capsys):
    printer = Printer(no_color=True)
    printer.emit({"title": "Title", "id": "id", "tags": None, "content": None, "excerpt": "body"})
    printer.emit({"name": "", "path": "ignored", "count": 1})
    assert capsys.readouterr().out == "Title  id\n  body\n    1  \n"


@pytest.mark.parametrize(
    "metadata", ["-t reviewed", "--title new", "-c work", "--clear-tags", "--clear-category"]
)
def test_metadata_edit_leaves_stdin_and_content_alone(monkeypatch, capsys, metadata):
    stdin = Mock(isatty=Mock(return_value=False), read=Mock(return_value="unrelated input"))
    op = AsyncMock(return_value={})
    monkeypatch.setattr(sys, "stdin", stdin)
    monkeypatch.setattr(notes, "update_note", op)
    assert run(capsys, "edit", "id", *metadata.split())[0] == 0
    stdin.read.assert_not_called()
    assert "content" not in op.await_args.kwargs


@pytest.mark.parametrize(
    ("args", "module", "name", "text", "kwargs"),
    [
        ("new Title", notes, "create_note", "body", {"title": "Title", "content": "body"}),
        ("edit ID -F -", notes, "update_note", "new", {"note_id": "ID", "content": "new"}),
        ("edit ID", notes, "update_note", "pipe", {"note_id": "ID", "content": "pipe"}),
        (
            "edit ID -t reviewed -F -",
            notes,
            "update_note",
            "pipe",
            {"note_id": "ID", "content": "pipe", "tags": ["reviewed"]},
        ),
        ("facts add -F -", facts, "add_facts_batch", "[{}]", {"facts": [{}]}),
        ("facts add -F -", facts, "add_facts_batch", "[]", {"facts": []}),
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
    assert run(capsys, "edit", "ID", "--clear-category", "--clear-tags", "-F", str(path))[0] == 0
    update.assert_awaited_once_with(note_id="ID", category="", tags=[], content="new body")
    monkeypatch.setattr(glossary, "set_glossary_entry", update)
    assert run(capsys, "gloss", "set", "term", "--clear-domain", "--clear-aliases")[0] == 0
    update.assert_awaited_with(term_or_id="term", domain=None, aliases=None)
    path.write_text('[{"subject": "s"}]')
    monkeypatch.setattr(facts, "add_facts_batch", update)
    assert run(capsys, "facts", "add", "-F", str(path))[0] == 0
    update.assert_awaited_with(facts=[{"subject": "s"}])
    path.write_text("[123]")
    assert run(capsys, "facts", "add", "-F", str(path))[0] == 2


@pytest.mark.parametrize(
    ("args", "module", "name"),
    [
        ("tags rename OLD new", tags, "rename_tag"),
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
        ([error_response(ErrorCode.INVALID_UUID, "bad id")], 2),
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
    assert run(capsys, "--json", "text")[0] == status
    cleanup.assert_awaited_once()
    sync.assert_called_once()


def test_show_failure_does_not_print_partial_result(monkeypatch, capsys):
    service = Mock(read=AsyncMock(return_value=Mock(to_dict=lambda: {"id": "id"})))
    deps = Deps(get_note_service=AsyncMock(return_value=service))
    read = partial(notes.read_note, deps=deps)
    monkeypatch.setattr(notes, "read_note", read)
    monkeypatch.setattr(notes, "get_note_links", AsyncMock(side_effect=RuntimeError))
    assert run(capsys, "show", str(UUID(int=1)), "--links", "--json")[0] == 1


@pytest.mark.parametrize("force", [False, True])
def test_index_is_explicit(monkeypatch, capsys, force):
    op = AsyncMock(return_value={"index_healthy": True})
    monkeypatch.setattr(health, "index_notes", op)
    monkeypatch.setattr(search, "list_notes", AsyncMock(return_value=[]))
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
        ("rm id", "notes.delete_note", {"note_id": "id"}),
        (
            "restore id rev",
            "versioning.restore_note_version",
            {"note_id": "id", "version_id": "rev"},
        ),
        ("--similar id -n 3", "search.search_notes", {"similar_to": "id", "limit": 3}),
        ("status", "health.get_status", {}),
        (
            "show id --links --history -n 3",
            "notes.read_note",
            {
                "note_id": "id",
                "include_links": True,
                "include_history": True,
                "history_limit": 3,
            },
        ),
        ("gloss", "glossary.query_glossary", {}),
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
    ],
)
def test_dispatch(monkeypatch, capsys, command, target, kwargs):
    module, name = target.split(".")
    ops = importlib.import_module(f"mcp_notes.ops.{module}")
    mock = create_autospec(getattr(ops, name), return_value={})
    monkeypatch.setattr(ops, name, mock)
    assert run(capsys, "--json", *command.split())[:2] == (0, "{}\n")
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
