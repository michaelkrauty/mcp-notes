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
    "restore": ("versioning", "restore_note_version"),
    "tags": ("tags", "list_tags"),
    "tags ls": ("tags", "list_tags"),
    "tags rename": ("tags", "rename_tag"),
    "tags merge": ("tags", "merge_tags"),
    "cat": ("categories", "list_categories"),
    "cat ls": ("categories", "list_categories"),
    "cat mv": ("categories", "move_category"),
    "gloss": ("glossary", "query_glossary"),
    "gloss set": ("glossary", "set_glossary_entry"),
    "gloss rm": ("glossary", "delete_glossary_entry"),
    "facts": ("facts", "find_facts"),
    "facts add": ("facts", "add_fact"),
    "facts edit": ("facts", "update_fact"),
    "facts rm": ("facts", "delete_fact"),
    "facts verify": ("integrity", "verify_facts"),
    "status": ("health", "get_status"),
    "index": ("health", "index_notes"),
}

_HELP = {
    "search": "Search by meaning and keywords (default)",
    "ls": "List notes, optionally filtering by tag or category",
    "show": "Read a note, optionally including links or history",
    "new": "Create a note from text, a file or stdin",
    "edit": "Change only the supplied fields of a note",
    "rm": "Delete a note, retaining its git history",
    "restore": "Restore a version from git history",
    "tags": "List tags, preview or apply a rename or merge",
    "cat": "List categories, preview or apply a move",
    "gloss": "List, search, set or remove glossary entries",
    "facts": "List, search, traverse, change or verify facts",
    "status": "Show note health and embedding configuration",
    "index": "Index changed notes, facts and glossary entries",
    "mcp": "Start the stdio MCP server",
    "skill": "Print the bundled skill or its path",
}
COMMANDS = frozenset(_HELP)
# Any other word after these commands starts a query.
_SUBCOMMANDS = {
    "gloss": {"set": "Update an entry or create it", "rm": "Remove an entry"},
    "facts": {
        "add": "Add one fact, or a JSON array with -F",
        "edit": "Change context, confidence or dates",
        "rm": "Remove a fact",
        "verify": "Check or revalidate fact sources",
    },
}
_GLOBAL_FLAGS = frozenset("--quiet --verbose --json --no-color --help --version".split())
_QUERY_VALUES = frozenset(
    "--dir --limit --tag --category --after --before --similar --domain --subject --predicate "
    "--object --subject-type --object-type --min-confidence --valid-at --entity --entity-type "
    "--neighbors --from --to --max-depth".split()
)


def _global_prefix(argv: Sequence[str]) -> int:
    """Count the leading arguments that are global options or their values."""
    i = 0
    while i < len(argv):
        arg = argv[i]
        if arg == "--dir":
            i += 2
        elif arg in _GLOBAL_FLAGS or arg.startswith("--dir=") or re.fullmatch(r"-[qvh]+", arg):
            i += 1
        else:
            return i
    return len(argv)


def route_argv(argv: Sequence[str]) -> list[str]:
    """Only global options can precede a command. Search flags start a query."""
    i = _global_prefix(argv)
    if i == len(argv):
        return list(argv)
    command, rest = argv[i], argv[i + 1 :]
    if command in _SUBCOMMANDS:
        j = _global_prefix(rest)
        if j < len(rest) and rest[j] in _SUBCOMMANDS[command]:
            return [*argv[:i], f"{command} {rest[j]}", *rest[:j], *rest[j + 1 :]]
    elif command in COMMANDS and command != "search":
        return list(argv)
    elif command != "search":
        return ["search", *_partition_query(argv)]
    return [*argv[:i], command, *_partition_query(rest)]


def _partition_query(rest: Sequence[str]) -> list[str]:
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
            takes_value = arg in _QUERY_VALUES or re.fullmatch(r"-[qvh]*[ntc]", arg)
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


def build_parser() -> argparse.ArgumentParser:  # noqa: PLR0915
    p = ArgumentParser(
        prog="notes",
        allow_abbrev=False,
        description="Search and manage Markdown notes, glossary entries and facts.",
        epilog="A bare query runs search. Use 'notes -- status' to search for a command name.",
    )
    _add_global_options(p, level=0)
    subs = p.add_subparsers(dest="command", required=True, metavar="COMMAND")

    def command(name: str, level: int = 1, parent: Any = subs) -> argparse.ArgumentParser:
        listed = {"help": _HELP[name]} if level == 1 and name in _HELP else {}
        sub = parent.add_parser(
            name,
            allow_abbrev=False,
            formatter_class=argparse.RawDescriptionHelpFormatter,
            **listed,
        )
        _add_global_options(sub, level=level)
        return sub  # type: ignore[no-any-return]

    def opts(sub: Any, *names: str) -> None:
        for name in names:
            if name == "limit":
                sub.add_argument("-n", "--limit", type=_positive_int)
            elif name == "tags":
                sub.add_argument("-t", "--tag", dest="tags", action="append")
            elif name == "category":
                sub.add_argument("-c", "--category")
            elif name in ("confidence", "min_confidence"):
                sub.add_argument("--" + name.replace("_", "-"), type=float)
            else:
                sub.add_argument("--" + name.replace("_", "-"))

    def query_group(name: str) -> argparse.ArgumentParser:
        sub = command(name)
        sub.add_argument("query", nargs="*")
        lines = [f"  {name} {child:<7} {text}" for child, text in _SUBCOMMANDS[name].items()]
        example = next(iter(_SUBCOMMANDS[name]))
        sub.epilog = "\n".join(
            ["subcommands:", *lines, "", f"Use 'notes {name} -- {example}' to search for a name."]
        )
        return sub

    s = command("search")
    s.add_argument("query", nargs="*")
    opts(s, "limit", "tags", "category", "after", "before")
    s.add_argument(
        "--similar", dest="similar_to", metavar="NOTE_ID", help="Find similar notes instead"
    )
    s = command("ls")
    opts(s, "tags", "category", "limit")
    s.add_argument("--sort", dest="sort_by", choices=["modified", "created", "title"])
    s = command("show")
    s.add_argument("note_id")
    s.add_argument("--links", dest="include_links", action="store_true")
    s.add_argument("--history", dest="include_history", action="store_true")
    s.add_argument(
        "-n", "--limit", dest="history_limit", type=_positive_int, help="Max history entries"
    )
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
            opts(tags, "tags")
            tags.add_argument("--clear-tags", action="store_true")
            category = s.add_mutually_exclusive_group()
            opts(category, "category")
            category.add_argument("--clear-category", action="store_true")
        else:
            opts(s, "tags", "category")
    s = command("rm")
    s.add_argument("note_id")
    s = command("restore")
    s.add_argument("note_id")
    s.add_argument("version_id")

    bulk = []
    children = command("tags").add_subparsers(dest="action", metavar="ls|rename|merge")
    command("ls", 2, children)
    bulk.append(s := command("rename", 2, children))
    s.add_argument("old_tag")
    s.add_argument("new_tag")
    bulk.append(s := command("merge", 2, children))
    s.add_argument("source_tags", nargs="+")
    s.add_argument("--into", dest="target_tag", required=True)
    children = command("cat").add_subparsers(dest="action", metavar="ls|mv")
    command("ls", 2, children)
    bulk.append(s := command("mv", 2, children))
    s.add_argument("old_path")
    s.add_argument("new_path")
    for s in bulk:
        s.add_argument("--apply", action="store_true", help="Write changes (default: preview)")

    s = query_group("gloss")
    s.add_argument("--exact", action="store_true", help="Look up an exact term or alias")
    opts(s, "domain", "limit")
    s = command("gloss set")
    s.add_argument("term_or_id")
    s.add_argument("text", nargs="*", metavar="EXPANSION DEFINITION")
    s.epilog = "Changes only the supplied fields. A new entry needs an expansion and a definition."
    s.add_argument("--term", help="Rename an existing entry")
    opts(s, "expansion", "definition")
    domain = s.add_mutually_exclusive_group()
    opts(domain, "domain")
    domain.add_argument("--clear-domain", action="store_true")
    aliases = s.add_mutually_exclusive_group()
    aliases.add_argument("--alias", dest="aliases", action="append")
    aliases.add_argument("--clear-aliases", action="store_true")
    s = command("gloss rm")
    s.add_argument("term_or_id")

    s = query_group("facts")
    opts(s, "subject", "predicate", "object", "subject_type", "object_type")
    opts(s, "min_confidence", "valid_at", "limit")
    s.add_argument("--entity", metavar="NAME", help="Facts with this subject or object")
    s.add_argument("--entity-type", help="Type for --entity or --neighbors")
    s.add_argument("--neighbors", dest="neighbors_of", metavar="ENTITY")
    s.add_argument("--from", dest="connect_from", metavar="ENTITY", help="Find paths from ENTITY")
    s.add_argument("--to", dest="connect_to", metavar="TARGET", help="End of the paths")
    s.add_argument("--max-depth", type=_positive_int, help="Max facts in a path (default: 3)")
    s = command("facts add")
    s.add_argument("triple", nargs="*", metavar="SUBJECT PREDICATE OBJECT")
    s.add_argument("-F", "--file", help="Read a JSON array of facts from FILE (- for stdin)")
    opts(s, "subject_type", "object_type", "context", "confidence", "valid_from", "valid_to")
    opts(s, "source_type", "source_id", "source_path", "source_hash", "source_location")
    s = command("facts edit")
    s.add_argument("fact_id")
    opts(s, "context", "confidence", "valid_from", "valid_to")
    s = command("facts rm")
    s.add_argument("fact_id")
    s = command("facts verify")
    s.add_argument("fact_id", nargs="?")
    s.add_argument(
        "--stale",
        dest="status",
        nargs="?",
        const="all",
        choices=["modified", "deleted", "all"],
        help="Which stale facts to list (default: all)",
    )
    s.add_argument(
        "--revalidate", action="store_true", help="Mark the selected sources as current again"
    )
    opts(s, "source_id", "source_type", "limit")

    command("status")
    s = command("index")
    s.add_argument("--force", action="store_true", help="Rebuild instead of indexing changes")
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
    try:
        if args.command in ("new", "edit"):
            _note_input(args)
        elif args.command in ("search", "gloss", "facts"):
            _query_input(args)
        elif args.command == "facts add":
            _fact_input(args)
        elif args.command == "gloss set":
            if args.text:
                if len(args.text) != 2 or args.expansion or args.definition:
                    raise UsageError("provide EXPANSION and DEFINITION once each")
                args.expansion, args.definition = args.text
            if not _arguments(args).keys() - {"term_or_id"}:
                raise UsageError("provide at least one field to set")
        elif args.command == "facts edit":
            if not _arguments(args).keys() - {"fact_id"}:
                raise UsageError("provide at least one field to update")
        elif args.command == "facts verify":
            _check_verify(args)
        elif args.command == "show" and args.history_limit and not args.include_history:
            raise UsageError("show -n requires --history")
    except (ValueError, OSError) as exc:
        # Includes JSONDecodeError and UnicodeDecodeError, but not backend errors.
        raise UsageError(str(exc)) from exc


def _query_input(args: argparse.Namespace) -> None:
    from datetime import date  # noqa: PLC0415

    words = args.query
    args.query = " ".join(words) if words else None
    if words and not args.query.strip():
        raise UsageError("provide a non-empty query")
    if args.command == "search":
        if args.query is None and args.similar_to is None:
            raise UsageError("provide a search query, or use 'notes ls' to list notes")
        for value in (args.after, args.before):
            if value is not None:
                date.fromisoformat(value)
    elif args.command == "gloss" and args.exact:
        if args.query is None:
            raise UsageError("--exact requires a term")
        args.term, args.query = args.query, None
    elif args.command == "facts":
        entity = args.entity is not None or args.neighbors_of is not None
        if entity and args.limit is not None:
            raise UsageError("-n cannot be combined with --entity or --neighbors")
        if args.entity_type is not None:
            if not entity or args.subject_type is not None:
                raise UsageError("--entity-type only applies to --entity or --neighbors")
            args.subject_type = args.entity_type
        if args.max_depth is not None and args.connect_from is None:
            raise UsageError("--max-depth requires --from")


def _fact_input(args: argparse.Namespace) -> None:
    if args.file is None:
        if len(args.triple) != 3:
            raise UsageError("provide SUBJECT PREDICATE OBJECT, or -F FILE")
        args.subject, args.predicate, args.object = args.triple
        return
    if args.triple or _arguments(args):
        raise UsageError("-F cannot be combined with other fact fields")
    args.facts = json.loads(_read_file(args.file))
    if not isinstance(args.facts, list) or not all(isinstance(f, dict) for f in args.facts):
        raise UsageError("batch must be a JSON array of fact objects")


def _check_verify(args: argparse.Namespace) -> None:
    listing = args.status is not None or args.limit is not None
    if args.revalidate:
        if args.fact_id is not None or listing:
            raise UsageError("--revalidate only accepts --source-id and --source-type")
    elif args.source_id is not None or args.source_type is not None:
        raise UsageError("--source-id and --source-type require --revalidate")
    elif args.fact_id is not None and listing:
        raise UsageError("--stale and -n cannot be combined with a fact ID")


_CLI_ONLY = frozenset(
    "command action json quiet verbose verbose_1 verbose_2 no_color dir file apply exact text "
    "triple entity_type revalidate clear_tags clear_category clear_domain clear_aliases".split()
)


def _arguments(args: argparse.Namespace) -> dict[str, Any]:
    """Preserve omitted operation defaults, especially UNSET versus explicit null."""
    values = {k: v for k, v in vars(args).items() if k not in _CLI_ONLY and v is not None}
    if args.command == "edit":
        if args.clear_tags:
            values["tags"] = []
        if args.clear_category:
            values["category"] = ""
    if args.command == "gloss set":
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

    action = getattr(args, "action", None)
    module, function = _OPERATIONS[f"{args.command} {action}" if action else args.command]
    if args.command == "facts add" and args.file is not None:
        function = "add_facts_batch"
    elif args.command == "facts verify" and args.revalidate:
        function = "revalidate_fact_sources"
    try:
        return await _call(module, function, **_arguments(args))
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
