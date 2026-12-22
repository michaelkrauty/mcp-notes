"""Command line interface for notes. Backend imports are deferred until execution."""

from __future__ import annotations

import argparse
import importlib
import json
import os
import re
import sys
from collections.abc import Sequence
from pathlib import Path
from typing import Any, Never

_OPERATIONS = {
    "search": ("search", "search_notes"),
    "ls": ("search", "list_notes"),
    "show": ("notes", "read_note"),
    "new": ("notes", "create_note"),
    "edit": ("notes", "update_note"),
    "rm": ("notes", "delete_note"),
    "similar": ("search", "find_similar_notes"),
    "restore": ("versioning", "restore_note_version"),
    "index": ("health", "index_notes"),
}
_GROUPS = {
    "tags": {"ls": "list_tags", "rename": "rename_tag", "merge": "merge_tags"},
    "cat": {"ls": "list_categories", "mv": "move_category"},
    "gloss": {
        "ls": "list_glossary",
        "lookup": "lookup_term",
        "search": "search_glossary",
        "add": "add_glossary_entry",
        "update": "update_glossary_entry",
        "rm": "delete_glossary_entry",
    },
    "facts": {
        "add": "add_fact",
        "add-batch": "add_facts_batch",
        "update": "update_fact",
        "rm": "delete_fact",
        "query": "query_facts",
        "entity": "get_entity",
        "ls": "list_facts",
        "search": "search_facts",
        "index": "index_facts",
        "connections": "find_connections",
        "neighbors": "get_neighbors",
    },
    "integrity": {
        "stale": "get_facts_with_stale_sources",
        "stats": "get_source_statistics",
        "check": "check_fact_integrity",
        "revalidate": "revalidate_fact_sources",
    },
    "report": {
        "index": "get_notes_index",
        "recent": "get_recent_notes",
        "orphans": "get_orphan_notes",
        "broken-links": "get_broken_links",
        "parse-errors": "get_parse_errors",
        "tags": "get_tags",
        "categories": "get_categories",
    },
}

_HELP = {
    "search": "Search by meaning and keywords (default)",
    "ls": "List notes, optionally filtering by tag or category",
    "show": "Read a note, optionally including links or history",
    "new": "Create a note from text, a file or stdin",
    "edit": "Change only the supplied fields of a note",
    "rm": "Delete a note, retaining its git history",
    "similar": "Find similar notes",
    "restore": "Restore a version from git history",
    "tags": "List tags, preview or apply a rename or merge",
    "cat": "List categories, preview or apply a move",
    "gloss": "Manage glossary entries and aliases",
    "facts": "Manage and query the fact graph",
    "integrity": "Check and revalidate fact sources",
    "report": "Read a note resource, such as broken-links or recent",
    "status": "Show note health and embedding configuration",
    "index": "Index changed notes, or rebuild with --force",
    "mcp": "Start the stdio MCP server",
    "skill": "Print the bundled skill or its path",
}
COMMANDS = frozenset(_HELP)
_GLOBAL_FLAGS = frozenset("--quiet --verbose --json --no-color --help --version".split())
_SEARCH_VALUES = frozenset("--limit --tag --category --after --before".split())


def route_argv(argv: Sequence[str]) -> list[str]:
    """Only global options can precede a command. Search flags start a query."""
    i = 0
    while i < len(argv):
        arg = argv[i]
        if arg == "--dir":
            i += 2
        elif arg in _GLOBAL_FLAGS or arg.startswith("--dir=") or re.fullmatch(r"-[qvh]+", arg):
            i += 1
        elif arg == "search":
            return [*argv[:i], "search", *_partition_search(argv[i + 1 :])]
        elif arg in COMMANDS:
            return list(argv)
        else:
            return ["search", *_partition_search(argv)]
    return list(argv)


def _partition_search(rest: Sequence[str]) -> list[str]:
    """Gather options before --, keeping filters like -tag:archive in the query."""
    opts: list[str] = []
    words: list[str] = []
    i = 0
    while i < len(rest):
        arg = rest[i]
        if arg == "--":
            words.extend(rest[i + 1 :])
            break
        if arg.startswith("-") and arg != "-" and not arg.startswith("-tag:"):
            opts.append(arg)
            # -qn takes the next token; -qn5 already contains its value.
            takes_value = (
                arg == "--dir" or arg in _SEARCH_VALUES or re.fullmatch(r"-[qvh]*[ntc]", arg)
            )
            if takes_value and i + 1 < len(rest) and rest[i + 1] != "--":
                i += 1
                opts.append(rest[i])
        else:
            words.append(arg)
        i += 1
    return opts + (["--"] + words if words else [])


def _add_global_options(p: argparse.ArgumentParser, *, level: int) -> None:
    from mcp_notes import __version__  # noqa: PLC0415

    default = argparse.SUPPRESS if level else False
    p.add_argument("--json", help="Print strict JSON", action="store_true", default=default)
    p.add_argument("-q", "--quiet", action="store_true", default=default)
    p.add_argument("--no-color", action="store_true", default=default)
    p.add_argument(
        "--dir",
        metavar="PATH",
        help="Override NOTES_DIR",
        default=argparse.SUPPRESS if level else None,
    )
    p.add_argument(
        "-v",
        "--verbose",
        dest=f"verbose_{level}" if level else "verbose",
        help="Log progress (-vv for debug)",
        action="count",
        default=argparse.SUPPRESS if level else 0,
    )
    p.add_argument("--version", action="version", version=f"notes {__version__}")


class UsageError(Exception):
    """Invalid command-line input."""


class ArgumentParser(argparse.ArgumentParser):
    def error(self, message: str) -> Never:
        raise UsageError(message)


def _positive_int(value: str) -> int:
    try:
        number = int(value)
    except ValueError as exc:
        raise argparse.ArgumentTypeError("expected a positive integer") from exc
    if number < 1:
        raise argparse.ArgumentTypeError("expected a positive integer")
    return number


def build_parser() -> argparse.ArgumentParser:  # noqa: PLR0912, PLR0915
    p = ArgumentParser(
        prog="notes",
        allow_abbrev=False,
        description="Search and manage Markdown notes, glossary entries and facts.",
        epilog="A bare query runs search. Use 'notes -- status' to search for a command name.",
    )
    _add_global_options(p, level=0)
    subs = p.add_subparsers(dest="command", required=True, metavar="COMMAND")

    def command(name: str, level: int = 1, parent: Any = subs) -> argparse.ArgumentParser:
        sub = parent.add_parser(
            name, help=_HELP.get(name) if level == 1 else None, allow_abbrev=False
        )
        _add_global_options(sub, level=level)
        return sub  # type: ignore[no-any-return]

    def opts(sub: argparse.ArgumentParser, *names: str) -> None:
        for name in names:
            if name == "limit":
                sub.add_argument("-n", "--limit", type=_positive_int)
            elif name == "tags":
                sub.add_argument("-t", "--tag", dest="tags", action="append")
            elif name == "category":
                sub.add_argument("-c", "--category")
            elif name in ("confidence", "min_confidence"):
                sub.add_argument("--" + name.replace("_", "-"), type=float)
            elif name == "max_depth":
                sub.add_argument("--max-depth", type=_positive_int)
            else:
                sub.add_argument("--" + name.replace("_", "-"))

    s = command("search")
    s.add_argument("query", nargs="+")
    opts(s, "limit", "tags", "category", "after", "before")
    s = command("ls")
    opts(s, "tags", "category", "limit")
    s.add_argument("--sort", dest="sort_by", choices=["modified", "created", "title"])
    s = command("show")
    s.add_argument("note_id")
    s.add_argument("--links", action="store_true")
    s.add_argument("--history", action="store_true")
    opts(s, "limit")
    for name in ("new", "edit"):
        s = command(name)
        s.add_argument("title" if name == "new" else "note_id")
        if name == "edit":
            s.add_argument("--title")
            s.epilog = "To edit metadata and read content from stdin together, use -F -."
        g = s.add_mutually_exclusive_group()
        g.add_argument("-F", "--file", help="Read UTF-8 content from FILE (- for stdin)")
        g.add_argument("--content")
        if name == "edit":
            tags = s.add_mutually_exclusive_group()
            tags.add_argument("-t", "--tag", dest="tags", action="append")
            tags.add_argument("--clear-tags", action="store_true")
            category = s.add_mutually_exclusive_group()
            category.add_argument("-c", "--category")
            category.add_argument("--clear-category", action="store_true")
        else:
            opts(s, "tags", "category")
    for name in ("rm", "similar", "restore"):
        s = command(name)
        s.add_argument("note_id")
        if name == "similar":
            opts(s, "limit")
        if name == "restore":
            s.add_argument("version_id")
    for group, names in _GROUPS.items():
        s = command(group)
        children = s.add_subparsers(dest="action", required=group in ("integrity", "report"))
        for name in names:
            c = command(name, 2, children)
            positions = {
                ("tags", "rename"): ("old_tag", "new_tag"),
                ("tags", "merge"): ("source_tags",),
                ("cat", "mv"): ("old_path", "new_path"),
                ("gloss", "lookup"): ("term",),
                ("gloss", "search"): ("query",),
                ("gloss", "add"): ("term", "expansion", "definition"),
                ("gloss", "update"): ("term_or_id",),
                ("gloss", "rm"): ("term_or_id",),
                ("facts", "add"): ("subject", "predicate", "object"),
                ("facts", "add-batch"): ("file",),
                ("facts", "update"): ("fact_id",),
                ("facts", "rm"): ("fact_id",),
                ("facts", "entity"): ("name",),
                ("facts", "search"): ("query",),
                ("facts", "connections"): ("source_entity",),
                ("facts", "neighbors"): ("entity",),
                ("integrity", "check"): ("fact_id",),
            }.get((group, name), ())
            for pos in positions:
                if pos == "file":
                    c.add_argument(
                        pos, nargs="?", default="-", help="JSON array file (default: stdin)"
                    )
                else:
                    c.add_argument(pos, nargs="+" if pos == "source_tags" else None)
            if (group, name) in (("tags", "rename"), ("tags", "merge"), ("cat", "mv")):
                c.add_argument(
                    "--apply", action="store_true", help="Write changes (default: preview)"
                )
            if (group, name) == ("tags", "merge"):
                c.add_argument("--into", dest="target_tag", required=True)
            if group == "gloss":
                if name in ("ls", "search"):
                    opts(c, "domain", "limit")
                if name in ("add", "update"):
                    if name == "update":
                        opts(c, "term", "expansion", "definition")
                        domain = c.add_mutually_exclusive_group()
                        domain.add_argument("--domain")
                        domain.add_argument("--clear-domain", action="store_true")
                        aliases = c.add_mutually_exclusive_group()
                        aliases.add_argument("--alias", dest="aliases", action="append")
                        aliases.add_argument("--clear-aliases", action="store_true")
                    else:
                        opts(c, "domain")
                        c.add_argument("--alias", dest="aliases", action="append")
            if group == "facts":
                fields = {
                    "add": (
                        "subject_type object_type context confidence valid_from valid_to "
                        "source_type source_id source_path source_hash source_location"
                    ),
                    "update": "context confidence valid_from valid_to",
                    "query": (
                        "subject predicate object subject_type object_type "
                        "min_confidence valid_at limit"
                    ),
                    "entity": "entity_type",
                    "ls": "limit subject_type object_type predicate",
                    "search": "limit",
                    "connections": "target_entity source_type target_type max_depth limit",
                    "neighbors": "entity_type",
                }.get(name, "").split()
                opts(c, *fields)
                if name == "index":
                    c.add_argument("--force", action="store_true")
            if group == "integrity":
                opts(
                    c,
                    *{"stale": ("status", "limit"), "revalidate": ("source_id", "source_type")}.get(
                        name, ()
                    ),
                )
            if group == "report" and name == "recent":
                opts(c, "limit")
    command("status")
    s = command("index")
    s.add_argument("--force", action="store_true")
    command("mcp")
    s = command("skill")
    s.add_argument("--path", action="store_true")
    return p


def read_skill() -> tuple[str, str]:
    """Prefer the bundled wheel resource; editable installs use the source file."""
    from importlib.resources import files  # noqa: PLC0415

    path = files("mcp_notes").joinpath("SKILL.md")
    if not path.is_file():
        path = Path(__file__).resolve().parents[2] / "skills/notes/SKILL.md"
    return path.read_text(encoding="utf-8"), str(path)


def _run_mcp() -> int:
    try:
        from mcp_notes.server import main  # noqa: PLC0415
    except ModuleNotFoundError as exc:
        if exc.name and (exc.name == "mcp" or exc.name.startswith("mcp.")):
            print("notes: error: MCP support is not installed", file=sys.stderr)
            return 2
        raise
    main()
    return 0


def _configure_logging(verbose: int, quiet: bool) -> None:
    import logging  # noqa: PLC0415

    level = logging.ERROR if quiet else logging.WARNING
    if verbose:
        level = logging.DEBUG if verbose > 1 else logging.INFO
    logging.basicConfig(
        level=level, stream=sys.stderr, format="%(levelname)s %(name)s: %(message)s"
    )


def _read_file(path: str) -> str:
    return sys.stdin.read() if path == "-" else Path(path).read_text(encoding="utf-8")


def _note_input(args: argparse.Namespace) -> None:
    if args.file is not None:
        args.content = _read_file(args.file)
    elif args.content is not None:
        return
    elif args.command == "edit" and _arguments(args).keys() - {"note_id"}:
        # Metadata-only edits must never consume a calling script's stdin.
        return
    elif not sys.stdin.isatty():
        content = sys.stdin.read()
        if content or args.command == "new":
            args.content = content
    if args.content is None:
        raise UsageError("provide --content, -F FILE or pipe note content on stdin")


def _prepare_input(args: argparse.Namespace) -> None:
    """Read before asyncio.run so the first Ctrl-C interrupts blocking stdin."""
    from datetime import date  # noqa: PLC0415

    try:
        if args.command in ("new", "edit"):
            _note_input(args)
        elif args.command == "facts" and args.action == "add-batch":
            args.facts = json.loads(_read_file(args.file))
            if not isinstance(args.facts, list) or not all(isinstance(f, dict) for f in args.facts):
                raise UsageError("batch must be a JSON array of fact objects")
        elif args.command in ("gloss", "facts") and args.action == "update":
            if not _arguments(args).keys() - {"term_or_id", "fact_id"}:
                raise UsageError("provide at least one field to update")
        elif args.command == "show" and args.limit is not None and not args.history:
            raise UsageError("show -n requires --history")
        elif args.command == "search":
            args.query = " ".join(args.query)
            if not args.query.strip():
                raise UsageError("provide a non-empty search query")
            for value in (args.after, args.before):
                if value is not None:
                    date.fromisoformat(value)
    except (ValueError, OSError) as exc:
        # Includes JSONDecodeError and UnicodeDecodeError, but not backend errors.
        raise UsageError(str(exc)) from exc


_CLI_ONLY = frozenset(
    "command action json quiet verbose verbose_1 verbose_2 no_color dir file apply links history "
    "clear_tags clear_category clear_domain clear_aliases".split()
)


def _arguments(args: argparse.Namespace) -> dict[str, Any]:
    """Preserve omitted operation defaults, especially UNSET versus explicit null."""
    values = {k: v for k, v in vars(args).items() if k not in _CLI_ONLY and v is not None}
    if args.command == "show":
        values.pop("limit", None)
    if args.command == "edit":
        if args.clear_tags:
            values["tags"] = []
        if args.clear_category:
            values["category"] = ""
    if args.command == "gloss" and args.action == "update":
        if args.clear_domain:
            values["domain"] = None
        if args.clear_aliases:
            values["aliases"] = None
    if hasattr(args, "apply"):
        values["dry_run"] = not args.apply
    return values


async def _call(module: str, function: str, **kwargs: Any) -> Any:
    """Resolve only the selected operation; no MCP registration or server startup."""
    from vector_core.errors import is_error_response  # noqa: PLC0415

    ops = importlib.import_module(f"mcp_notes.ops.{module}")
    result = await getattr(ops, function)(**kwargs)
    # List-returning operations preserve the MCP singleton error list convention.
    item = result[0] if isinstance(result, list) and len(result) == 1 else result
    if isinstance(item, dict) and is_error_response(item):
        message = item.get("message") or item["error_code"]
        if item["error_code"] in ("invalid_uuid", "invalid_input", "validation_failed"):
            raise UsageError(message)
        raise RuntimeError(message)
    if function == "add_facts_batch" and result.get("errors"):
        raise UsageError(f"added {result['added']} facts; invalid rows: {result['errors']}")
    if function == "index_notes" and result.get("index_healthy") is False:
        raise RuntimeError("indexing incomplete; check backend availability and retry")
    return result


async def _execute(args: argparse.Namespace) -> Any:
    from mcp_notes import singletons  # noqa: PLC0415

    try:
        cmd = args.command
        if cmd == "status":
            return {
                "health": await _call("health", "check_note_health"),
                "embedding": await _call("health", "get_embedding_status"),
            }
        if cmd in _GROUPS:
            module = {"cat": "categories", "gloss": "glossary", "report": "reports"}.get(cmd, cmd)
            function = _GROUPS[cmd][args.action or "ls"]
        else:
            module, function = _OPERATIONS[cmd]
        result = await _call(module, function, **_arguments(args))
        if cmd == "show" and (args.links or args.history):
            result = {"note": result}
            if args.links:
                result["links"] = await _call("links", "get_note_links", note_id=args.note_id)
            if args.history:
                result["history"] = await _call(
                    "versioning", "get_note_history", note_id=args.note_id, limit=args.limit or 10
                )
        return result
    finally:
        try:
            await singletons.cleanup_async_resources()
        finally:
            singletons.cleanup_sync_resources()


def _run_backend_command(args: argparse.Namespace) -> int:
    import asyncio  # noqa: PLC0415

    from mcp_notes.cli_format import Printer  # noqa: PLC0415

    _configure_logging(args.verbose, args.quiet)
    _prepare_input(args)
    result = asyncio.run(_execute(args))
    # Do not write partial results if a follow-up operation or cleanup failed.
    Printer(json_output=args.json, quiet=args.quiet, no_color=args.no_color).emit(result)
    return 0


def main(argv: Sequence[str] | None = None) -> int:  # noqa: PLR0911
    raw = list(sys.argv[1:] if argv is None else argv)
    if not raw:
        sys.stderr.write(
            "usage: notes [search] QUERY [options]\n       notes COMMAND [options]\n"
            "Run 'notes --help' for details.\n"
        )
        return 2
    try:
        try:
            args = build_parser().parse_args(route_argv(raw))
        except SystemExit as exc:  # argparse --help and --version
            return exc.code if isinstance(exc.code, int) else 2
        args.verbose += getattr(args, "verbose_1", 0) + getattr(args, "verbose_2", 0)
        if args.dir is not None:
            if not args.dir.strip():
                raise UsageError("--dir must not be blank")
            os.environ["NOTES_DIR"] = str(Path(args.dir).expanduser().resolve())
        if args.command == "skill":
            text, path = read_skill()
            if args.json or args.path:
                from mcp_notes.cli_format import Printer  # noqa: PLC0415

                payload = {"path": path} if args.path else {"skill": text}
                Printer(json_output=args.json).emit(payload if args.json else path)
            else:
                sys.stdout.write(text)
            return 0
        if args.command == "mcp":
            return _run_mcp()
        return _run_backend_command(args)
    except KeyboardInterrupt:
        print("notes: error: interrupted", file=sys.stderr)
        return 130
    except UsageError as exc:
        print(f"notes: error: {exc}", file=sys.stderr)
        return 2
    except Exception as exc:
        print(f"notes: error: {exc or type(exc).__name__}", file=sys.stderr)
        return 1


if __name__ == "__main__":
    sys.exit(main())
