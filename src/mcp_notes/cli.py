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

from vector_core.cli_utils import emit_error, extract_error_info, run_cli, suggest_command

# Every command, the operation that it runs and what it does
_COMMANDS = {
    "search": ("search.search_notes", "Search notes by meaning and keywords (default)"),
    "ls": ("search.list_notes", "List notes, optionally filtered by tag or category"),
    "show": ("notes.read_notes", "Print notes, optionally with their links or versions"),
    "new": ("notes.create_note", "Create a note from text, a file or stdin"),
    "edit": ("notes.update_note", "Change only the supplied fields of a note"),
    "rm": ("notes.delete_notes", "Delete notes, which stay in the git history"),
    "restore": ("versioning.restore_note_version", "Restore a note from its git history"),
    "tags": ("tags.list_tags", "List tags, rename or merge them"),
    "tags ls": ("tags.list_tags", "List tags with their note counts"),
    "tags rename": ("tags.merge_tags", "Rename a tag in every note"),
    "tags merge": ("tags.merge_tags", "Merge tags into one in every note"),
    "cat": ("categories.list_categories", "List categories or move one"),
    "cat ls": ("categories.list_categories", "List categories with their note counts"),
    "cat mv": ("categories.move_category", "Move or rename a category with its children"),
    "gloss": ("glossary.query_glossary", "List, search, set or remove glossary entries"),
    "gloss ls": ("glossary.query_glossary", "List glossary entries"),
    "gloss set": ("glossary.set_glossary_entry", "Change an entry or create it"),
    "gloss rm": ("glossary.delete_glossary_entry", "Remove an entry"),
    "facts": ("facts.find_facts", "List, search, traverse, change or verify facts"),
    "facts ls": ("facts.find_facts", "List facts, optionally filtered"),
    "facts add": ("facts.add_fact", "Add a fact, or a JSON array of facts with -F"),
    "facts edit": ("facts.update_fact", "Change the context, confidence or dates of a fact"),
    "facts rm": ("facts.delete_fact", "Remove a fact"),
    "facts verify": ("integrity.verify_facts", "Find facts with stale sources or revalidate them"),
    "status": ("health.get_status", "Show note health and embedding configuration"),
    "index": ("health.index_notes", "Index changed notes, facts and glossary entries"),
    "mcp": ("", "Start the stdio MCP server"),
    "skill": ("", "Print the bundled skill or its path"),
}
COMMANDS = frozenset(name for name in _COMMANDS if " " not in name)
_SUBCOMMANDS = {
    group: [name.split()[1] for name in _COMMANDS if name.startswith(f"{group} ")]
    for group in ("tags", "cat", "gloss", "facts")
}
_ALIASES = {"list": "ls"}
# Any other word after these commands starts a query.
_QUERIES = frozenset({"search", "gloss", "facts"})
_GLOBAL_FLAGS = frozenset("--quiet --verbose --json --no-color --help --version".split())
# Including --sort of ls, which can come before it
_QUERY_VALUES = frozenset(
    "--dir --limit --sort --tag --category --after --before --similar --domain --subject "
    "--predicate --object --subject-type --object-type --min-confidence --valid-at --entity "
    "--entity-type --neighbors --from --to --max-depth".split()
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


def _first_word(argv: Sequence[str]) -> tuple[Sequence[str], str | None, Sequence[str]]:
    """Split the arguments at the first that is not a global option."""
    i = _global_prefix(argv)
    word = _ALIASES.get(argv[i], argv[i]) if i < len(argv) else None
    return argv[:i], word, argv[i + 1 :]


def route_argv(argv: Sequence[str]) -> list[str]:  # noqa: PLR0911
    """Only global options can precede a command, except for ls. Search flags start a query."""
    options, command, rest = _first_word(argv)
    if command is None:
        return list(argv)
    if command == "help" and not rest:
        return [*options, "--help"]
    if command in _SUBCOMMANDS:
        inner, child, tail = _first_word(rest)
        if child in _SUBCOMMANDS[command]:
            return [*options, f"{command} {child}", *inner, *tail]
        if child == "help" and not tail:
            return [*options, command, "--help"]
    if command == "search":
        return [*options, command, *_partition_query(rest)]
    if command in _QUERIES:
        return [*options, *_query_or_list(command, f"{command} ls", rest)]
    if command in COMMANDS:
        return [*options, command, *rest]
    return _query_or_list("search", "ls", argv)


def _query_or_list(query: str, listing: str, argv: Sequence[str]) -> list[str]:
    """Search, unless options are all that comes with an ls that is not marked as a query."""
    routed = _partition_query(argv)
    lone = _ALIASES.get(routed[-1], routed[-1]) if routed[-2:-1] == ["--"] else None
    if lone == "ls" and "--" not in argv and "--exact" not in argv:
        return [listing, *routed[:-2]]
    return [query, *routed]


def _suggestion(argv: Sequence[str]) -> str:
    """Point out the command that a word misspells, as it is taken for a query otherwise."""
    _, word, rest = _first_word(argv)
    group = ""
    commands = COMMANDS
    if word in _SUBCOMMANDS:
        group = f"{word} "
        commands = frozenset(_SUBCOMMANDS[word])
        _, word, _ = _first_word(rest)
    if word is None or word.startswith("-") or word in commands:
        return ""
    match = suggest_command(word, commands)
    return f"did you mean 'notes {group}{match}'?" if match else ""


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


# What the command got wrong, rather than what went wrong while it ran
_INPUT_ERRORS = frozenset({"invalid_input", "invalid_uuid", "validation_failed", "config_error"})


class CommandError(Exception):
    """A failure to report. Invalid input unless it has another code."""

    def __init__(
        self, message: str, code: str = "invalid_input", details: dict[str, Any] | None = None
    ) -> None:
        super().__init__(message)
        self.code = code
        self.details = details


class ArgumentParser(argparse.ArgumentParser):
    def error(self, message: str) -> Never:
        raise CommandError(message)


def _positive_int(value: str) -> int:
    try:
        number = int(value)
    except ValueError as exc:
        raise argparse.ArgumentTypeError("expected a positive integer") from exc
    if number < 1:
        raise argparse.ArgumentTypeError("expected a positive integer")
    return number


def _add_global_options(p: argparse.ArgumentParser, *, sub: bool) -> None:
    from mcp_notes import __version__  # noqa: PLC0415

    default = argparse.SUPPRESS if sub else False
    p.add_argument(
        "--json", help="Print JSON, including errors", action="store_true", default=default
    )
    p.add_argument(
        "-q", "--quiet", help="Print no hints or warnings", action="store_true", default=default
    )
    p.add_argument("--no-color", help="Print plain text", action="store_true", default=default)
    p.add_argument(
        "--dir",
        metavar="PATH",
        help="Override NOTES_DIR",
        default=argparse.SUPPRESS if sub else None,
    )
    p.add_argument(
        "-v",
        "--verbose",
        dest="sub_verbose" if sub else "verbose",
        help="Log progress (-vv for debug)",
        action="count",
        default=argparse.SUPPRESS if sub else 0,
    )
    p.add_argument(
        "--version", help="Print the version", action="version", version=f"notes {__version__}"
    )


_DATE = {"metavar": "YYYY-MM-DD"}
_SHARE = {"type": float, "metavar": "0.0-1.0"}
_FORMS: dict[str, tuple[list[str], dict[str, Any]]] = {
    "limit": (["-n", "--limit"], {"type": _positive_int, "metavar": "N"}),
    "tags": (["-t", "--tag"], {"dest": "tags", "action": "append", "metavar": "TAG"}),
    "category": (["-c", "--category"], {"metavar": "PATH"}),
    "after": (["--after"], _DATE),
    "before": (["--before"], _DATE),
    "valid_at": (["--valid-at"], _DATE),
    "valid_from": (["--valid-from"], _DATE),
    "valid_to": (["--valid-to"], _DATE),
    "confidence": (["--confidence"], _SHARE),
    "min_confidence": (["--min-confidence"], _SHARE),
    "source_type": (["--source-type"], {"choices": ["note", "document", "glossary", "manual"]}),
    "files": (["--files"], {"action": "store_true"}),
}


def _opts(sub: Any, **helps: str) -> None:
    """Add options that several commands have, each with the help for this one."""
    for name, text in helps.items():
        flags, settings = _FORMS.get(name, (["--" + name.replace("_", "-")], {}))
        sub.add_argument(*flags, help=text, **settings)


def _note_argument(sub: argparse.ArgumentParser) -> None:
    sub.add_argument("note_id", metavar="NOTE", help="UUID or file path of the note")


def _fact_filters(sub: argparse.ArgumentParser) -> None:
    _opts(
        sub,
        subject="Only facts with this subject",
        predicate="Only facts with this predicate",
        object="Only facts with this object",
        subject_type="Only facts with a subject of this type",
        object_type="Only facts with an object of this type",
        min_confidence="Only facts with at least this confidence",
        valid_at="Only facts valid on this date",
        limit="Maximum results (default: 20)",
    )


def _file_option(sub: Any, what: str) -> None:
    sub.add_argument("-F", "--file", metavar="FILE", help=f"Read {what} from FILE (- for stdin)")


def build_parser() -> argparse.ArgumentParser:  # noqa: PLR0915
    p = ArgumentParser(
        prog="notes",
        allow_abbrev=False,
        description="Search and manage Markdown notes, glossary entries and facts.",
        epilog="A bare query runs search. Use 'notes -- status' to search for a command name.",
    )
    _add_global_options(p, sub=False)
    subs = p.add_subparsers(dest="command", required=True, metavar="COMMAND")

    def command(name: str) -> argparse.ArgumentParser:
        text = _COMMANDS[name][1]
        # Subcommands are listed in the help of their group instead.
        listed: dict[str, Any] = {} if " " in name else {"help": text}
        epilog = None
        if name in _SUBCOMMANDS:
            children = [(child, _COMMANDS[f"{name} {child}"][1]) for child in _SUBCOMMANDS[name]]
            lines = ["subcommands:", *(f"  {name} {child:<7} {about}" for child, about in children)]
            if name in _QUERIES:
                lines += ["", f"Use 'notes {name} -- ls' to search for the name of a subcommand."]
            epilog = "\n".join(lines)
        sub = subs.add_parser(
            name,
            allow_abbrev=False,
            formatter_class=argparse.RawDescriptionHelpFormatter,
            description=f"{text}.",
            epilog=epilog,
            **listed,
        )
        _add_global_options(sub, sub=True)
        return sub

    s = command("search")
    s.add_argument(
        "query",
        nargs="*",
        help="Text, optionally with tag:, -tag:, category:, title:, after: and before:. "
        "Quote a value with spaces, as in 'title:\"release plan\"'",
    )
    _opts(
        s,
        limit="Maximum results (default: 10, at most 100)",
        tags="Only notes with this tag (repeatable)",
        category="Only notes in this category or its children",
        after="Only notes created on or after this date",
        before="Only notes created before this date",
        files="Print distinct local file paths, counting files toward the limit",
    )
    s.add_argument(
        "--similar", dest="similar_to", metavar="NOTE", help="Find notes similar to this one"
    )
    s = command("ls")
    _opts(
        s,
        tags="Only notes with this tag (repeatable)",
        category="Only notes in this category or its children",
        limit="Maximum results (default: 50)",
        files="Print only the path of each file",
    )
    s.add_argument(
        "--sort",
        dest="sort_by",
        choices=["modified", "created", "title"],
        help="Order, with the latest first for dates (default: modified)",
    )
    s = command("show")
    s.add_argument("targets", nargs="+", metavar="NOTE", help="UUID or file path of a note")
    s.add_argument(
        "--links",
        dest="include_links",
        action="store_true",
        help="Add outgoing, incoming and broken links",
    )
    s.add_argument(
        "--history",
        dest="include_history",
        action="store_true",
        help="Add git versions, newest first. Also finds those of a deleted note",
    )
    s.add_argument(
        "-n",
        "--limit",
        dest="history_limit",
        type=_positive_int,
        metavar="N",
        help="Maximum versions (default: 10)",
    )
    s = command("new")
    s.add_argument("title", help="Title of the note")
    g = s.add_mutually_exclusive_group()
    _file_option(g, "UTF-8 content")
    _opts(g, content="Markdown content ('' for an empty note)")
    _opts(s, tags="Tag of the note (repeatable)", category="Category, such as work/projects")
    s = command("edit")
    _note_argument(s)
    s.epilog = "To edit metadata and read content from stdin together, use -F -."
    _opts(s, title="New title")
    g = s.add_mutually_exclusive_group()
    _file_option(g, "new UTF-8 content")
    _opts(g, content="New Markdown content ('' for none)")
    g = s.add_mutually_exclusive_group()
    _opts(g, tags="Replace all tags with this one (repeatable)")
    g.add_argument("--clear-tags", action="store_true", help="Remove all tags")
    g = s.add_mutually_exclusive_group()
    _opts(g, category="Move the note to this category")
    g.add_argument("--clear-category", action="store_true", help="Move it out of its category")
    s = command("rm")
    s.add_argument("targets", nargs="+", metavar="NOTE", help="UUID or file path of a note")
    s = command("restore")
    _note_argument(s)
    s.add_argument("version_id", metavar="VERSION", help="Commit SHA from 'show --history'")

    command("tags")
    command("tags ls")
    s = command("tags rename")
    s.add_argument("source_tags", nargs=1, metavar="OLD", help="Tag to rename")
    s.add_argument("target_tag", metavar="NEW", help="Its new name")
    bulk = [s]
    s = command("tags merge")
    s.add_argument("source_tags", nargs="+", metavar="TAG", help="Tag to replace")
    s.add_argument("--into", dest="target_tag", metavar="TAG", required=True, help="The one to use")
    bulk.append(s)
    command("cat")
    command("cat ls")
    s = command("cat mv")
    s.add_argument("old_path", metavar="OLD", help="Category to move, such as work/projects")
    s.add_argument("new_path", metavar="NEW", help="Its new path ('' for the top level)")
    bulk.append(s)
    for s in bulk:
        s.add_argument("--apply", action="store_true", help="Write changes (default: preview)")

    s = command("gloss")
    s.add_argument("query", nargs="*", help="Text to search for. Without it, entries are listed")
    s.add_argument("--exact", action="store_true", help="Look up an exact term or alias")
    _opts(s, domain="Only entries of this domain", limit="Maximum results (default: 20)")
    s = command("gloss ls")
    _opts(s, domain="Only entries of this domain", limit="Maximum results (default: 20)")
    s = command("gloss set")
    s.add_argument("term_or_id", metavar="TERM", help="Term, alias or UUID")
    s.add_argument(
        "text",
        nargs="*",
        metavar="EXPANSION DEFINITION",
        help="Both, instead of --expansion and --definition",
    )
    s.epilog = "Changes only the supplied fields. A new entry needs an expansion and a definition."
    _opts(
        s,
        term="Rename an existing entry",
        expansion="What the term stands for",
        definition="What it means",
    )
    g = s.add_mutually_exclusive_group()
    _opts(g, domain="Subject area, such as software")
    g.add_argument("--clear-domain", action="store_true", help="Remove the domain")
    g = s.add_mutually_exclusive_group()
    g.add_argument(
        "--alias",
        dest="aliases",
        action="append",
        metavar="ALIAS",
        help="Replace all aliases with this one (repeatable)",
    )
    g.add_argument("--clear-aliases", action="store_true", help="Remove all aliases")
    s = command("gloss rm")
    s.add_argument("term_or_id", metavar="TERM", help="Term, alias or UUID")

    s = command("facts")
    s.add_argument("query", nargs="*", help="Text to search for. Does not combine with filters")
    _fact_filters(s)
    s.add_argument("--entity", metavar="NAME", help="Facts with this subject or object")
    s.add_argument(
        "--entity-type", metavar="TYPE", help="Type of the --entity or --neighbors entity"
    )
    s.add_argument(
        "--neighbors", dest="neighbors_of", metavar="NAME", help="Entities one fact away from NAME"
    )
    s.add_argument("--from", dest="connect_from", metavar="NAME", help="Find paths from NAME")
    s.add_argument("--to", dest="connect_to", metavar="NAME", help="Only paths that end at NAME")
    s.add_argument(
        "--max-depth",
        type=_positive_int,
        metavar="N",
        help="Maximum facts in a path (default: 3, at most 10)",
    )
    _fact_filters(command("facts ls"))
    s = command("facts add")
    s.add_argument(
        "triple",
        nargs="*",
        metavar="SUBJECT PREDICATE OBJECT",
        help="The fact, such as Project uses Library",
    )
    _file_option(s, "a JSON array of facts, with the options below as keys,")
    _opts(
        s,
        subject_type="Type of the subject, such as person",
        object_type="Type of the object, such as organization",
        context="Description of the circumstances",
        confidence="How certain the fact is (default: 1.0)",
        valid_from="First date it holds",
        valid_to="Last date it holds",
        source_type="Kind of source it came from",
        source_id="UUID of the source note or glossary entry",
        source_path="Path of the source document",
        source_hash="Content hash of the source document",
        source_location="Location in the source, such as page 3",
    )
    s = command("facts edit")
    s.add_argument("fact_id", metavar="FACT_ID", help="UUID of the fact")
    _opts(
        s,
        context="New context ('' clears)",
        confidence="New confidence",
        valid_from="New first date ('' clears)",
        valid_to="New last date ('' clears)",
    )
    s = command("facts rm")
    s.add_argument("fact_id", metavar="FACT_ID", help="UUID of the fact")
    s = command("facts verify")
    s.add_argument("fact_id", nargs="?", metavar="FACT_ID", help="Only check this fact")
    s.add_argument(
        "--stale",
        dest="status",
        nargs="?",
        const="all",
        choices=["modified", "deleted", "all"],
        help="Which stale sources to look for (default: all)",
    )
    s.add_argument(
        "--revalidate", action="store_true", help="Mark the selected sources as current again"
    )
    _opts(
        s,
        source_id="Revalidate this note or glossary entry in every fact",
        source_type="Revalidate every source of this type",
        limit="Maximum facts (default: 50)",
    )

    command("status")
    s = command("index")
    s.add_argument("--force", action="store_true", help="Rebuild instead of indexing changes")
    command("mcp")
    s = command("skill")
    s.add_argument("--path", action="store_true", help="Print where the skill is installed")
    return p


def read_skill() -> tuple[str, str]:
    """Prefer the bundled wheel resource; editable installs use the source file."""
    from importlib.resources import files  # noqa: PLC0415

    path = files("mcp_notes").joinpath("SKILL.md")
    if not path.is_file():
        path = Path(__file__).resolve().parents[2] / "skills/notes/SKILL.md"
    return path.read_text(encoding="utf-8"), str(path)


def _run_skill(args: argparse.Namespace) -> int:
    text, path = read_skill()
    if args.json or args.path:
        from mcp_notes.cli_format import Printer  # noqa: PLC0415

        payload = {"path": path} if args.path else {"skill": text}
        Printer(json_output=args.json).emit(payload if args.json else path)
    else:
        sys.stdout.write(text)
    return 0


def _run_mcp() -> int:
    try:
        from mcp_notes.server import main  # noqa: PLC0415
    except ModuleNotFoundError as exc:
        if exc.name and (exc.name == "mcp" or exc.name.startswith("mcp.")):
            raise CommandError("MCP support is not installed", "config_error") from exc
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
    if args.content is not None:
        return
    content = ""
    if args.file is not None:
        content = _read_file(args.file)
    elif args.command == "edit" and _arguments(args).keys() - {"note_id"}:
        # Metadata-only edits must never consume a calling script's stdin.
        return
    elif sys.stdin is not None and not sys.stdin.isatty():
        content = sys.stdin.read()
    # An empty pipe or file is more likely a mistake than an empty note.
    if not content.strip():
        raise CommandError(
            "no content; provide --content TEXT, -F FILE or stdin, or --content '' for none"
        )
    args.content = content


def _prepare_input(args: argparse.Namespace) -> None:
    """Read before asyncio.run so the first Ctrl-C interrupts blocking stdin."""
    try:
        if args.command in ("new", "edit"):
            _note_input(args)
        elif args.command in _QUERIES:
            _query_input(args)
        elif args.command == "facts add":
            _fact_input(args)
        elif args.command == "gloss set":
            if args.text:
                if len(args.text) != 2 or args.expansion or args.definition:
                    raise CommandError("provide EXPANSION and DEFINITION once each")
                args.expansion, args.definition = args.text
            if not _arguments(args).keys() - {"term_or_id"}:
                raise CommandError("provide at least one field to set")
        elif args.command == "facts edit":
            if not _arguments(args).keys() - {"fact_id"}:
                raise CommandError("provide at least one field to update")
        elif args.command == "facts verify":
            _check_verify(args)
        elif args.command == "show" and args.history_limit and not args.include_history:
            raise CommandError("show -n requires --history")
    except (ValueError, OSError) as exc:
        # Includes JSONDecodeError and UnicodeDecodeError, but not backend errors.
        raise CommandError(str(exc)) from exc


def _query_input(args: argparse.Namespace) -> None:
    words = args.query
    args.query = " ".join(words) if words else None
    if words and not args.query.strip():
        raise CommandError("provide a non-empty query")
    if args.command == "search":
        if not _arguments(args).keys() - {"limit"}:
            raise CommandError("provide a query or a filter, or use 'notes ls' to list notes")
    elif args.command == "gloss" and args.exact:
        if args.query is None:
            raise CommandError("--exact requires a term")
        if args.limit is not None:
            raise CommandError("-n cannot be combined with --exact")
        args.term, args.query = args.query, None
    elif args.command == "facts":
        if args.entity_type is not None:
            entity = args.entity is not None or args.neighbors_of is not None
            if not entity or args.subject_type is not None:
                raise CommandError("--entity-type only applies to --entity or --neighbors")
            args.subject_type = args.entity_type
        if args.connect_from is None and (args.connect_to or args.max_depth):
            raise CommandError("--to and --max-depth require --from")


def _fact_input(args: argparse.Namespace) -> None:
    if args.file is None:
        if len(args.triple) != 3:
            raise CommandError("provide SUBJECT PREDICATE OBJECT, or -F FILE")
        args.subject, args.predicate, args.object = args.triple
        return
    if args.triple or _arguments(args):
        raise CommandError("-F cannot be combined with other fact fields")
    args.facts = json.loads(_read_file(args.file))
    if not isinstance(args.facts, list):
        raise CommandError("batch must be a JSON array of facts")


def _check_verify(args: argparse.Namespace) -> None:
    listing = args.status is not None or args.limit is not None
    selected = args.source_id is not None or args.source_type is not None
    if args.revalidate and listing:
        raise CommandError("--stale and -n cannot be combined with --revalidate")
    if args.revalidate and selected == (args.fact_id is not None):
        raise CommandError("--revalidate needs a fact ID, or --source-id or --source-type")
    if selected and not args.revalidate:
        raise CommandError("--source-id and --source-type require --revalidate")
    if args.fact_id is not None and listing:
        raise CommandError("--stale and -n cannot be combined with a fact ID")


_CLI_ONLY = frozenset(
    "command json quiet verbose sub_verbose no_color dir file files apply exact text triple "
    "entity_type revalidate clear_tags clear_category clear_domain clear_aliases".split()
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


async def _call(operation: str, **kwargs: Any) -> Any:
    """Resolve only the selected operation; no MCP registration or server startup."""
    module, function = operation.split(".")
    ops = importlib.import_module(f"mcp_notes.ops.{module}")
    result = await getattr(ops, function)(**kwargs)
    if error := extract_error_info(result):
        code, message, details = error
        raise CommandError(message, code, details)
    return result


async def _execute(args: argparse.Namespace) -> Any:
    from mcp_notes import singletons  # noqa: PLC0415

    operation = _COMMANDS[args.command][0]
    if args.command == "facts add" and args.file is not None:
        operation = "facts.add_facts_batch"
    elif args.command == "facts verify" and args.revalidate:
        operation = "integrity.revalidate_fact_sources"
    values = _arguments(args)
    if args.command == "search" and args.files:
        values["files"] = True
    try:
        for name in ("note_id", "similar_to"):
            if name in values:
                note = await _call("notes.resolve_note", target=values[name])
                values[name] = note["id"]
        return await _call(operation, **values)
    finally:
        try:
            await singletons.cleanup_async_resources()
        finally:
            singletons.cleanup_sync_resources()


def _shortfall(command: str, result: Any) -> str:
    """Say what a command left undone, although it has a result."""
    if command == "facts add" and result.get("errors"):
        total = len(result["results"]) + len(result["errors"])
        return f"{len(result['errors'])} of {total} facts were not added"
    if command == "status":
        return str(result.get("embedding", {}).get("error", ""))
    if command == "index" and result.get("index_healthy") is False:
        return "indexing is incomplete; check that the backends are available and retry"
    return ""


def _run_backend_command(args: argparse.Namespace, suggestion: str) -> int:
    import asyncio  # noqa: PLC0415

    from mcp_notes.cli_format import Printer, only_files  # noqa: PLC0415

    _configure_logging(args.verbose, args.quiet)
    _prepare_input(args)
    result = asyncio.run(_execute(args))
    if args.command == "ls" and args.files:
        result = only_files(result)
    printer = Printer(json_output=args.json, quiet=args.quiet, no_color=args.no_color)
    # A search always leaves out what matches less well, so that is not worth a warning.
    ranked = any(getattr(args, name, None) for name in ("query", "similar_to"))
    if args.command == "search" and args.query:
        from mcp_notes.search.filters import parse_search_query  # noqa: PLC0415

        ranked = bool(parse_search_query(args.query).query)
    printer.emit(result, ranked=ranked)
    if suggestion:
        printer.note(suggestion)
    if shortfall := _shortfall(args.command, result):
        emit_error("incomplete", shortfall)
        return 1
    return 0


def _run(raw: list[str]) -> int:
    try:
        args = build_parser().parse_args(route_argv(raw))
    except SystemExit as exc:  # argparse --help and --version
        return exc.code if isinstance(exc.code, int) else 2
    except CommandError as exc:
        suggestion = _suggestion(raw)
        raise CommandError(f"{exc}; {suggestion}" if suggestion else str(exc)) from exc
    args.verbose += getattr(args, "sub_verbose", 0)
    if args.dir is not None:
        if not args.dir.strip():
            raise CommandError("--dir must not be blank")
        os.environ["NOTES_DIR"] = str(Path(args.dir).expanduser().resolve())
    if args.command == "skill":
        return _run_skill(args)
    if args.command == "mcp":
        return _run_mcp()
    # A query of one word is the most likely to be a mistyped command.
    words: list[str] = getattr(args, "query", None) or []
    lone = len(words) == 1 and " " not in words[0]
    return _run_backend_command(args, _suggestion(raw) if lone else "")


def _main(raw: list[str]) -> int:
    if not raw:
        sys.stderr.write(
            "usage: notes [search] QUERY [options]\n       notes COMMAND [options]\n"
            "Run 'notes --help' for details.\n"
        )
        return 2
    json_mode = "--json" in (raw[: raw.index("--")] if "--" in raw else raw)
    try:
        return _run(raw)
    except KeyboardInterrupt:
        emit_error("interrupted", "interrupted", json_mode=json_mode)
        return 130
    except BrokenPipeError:
        raise
    except CommandError as exc:
        code, details = exc.code, exc.details
        emit_error(code, str(exc), json_mode=json_mode, details=details)
    except Exception as exc:
        from mcp_notes.ops.errors import error_code  # noqa: PLC0415

        code = error_code(exc)
        emit_error(code, str(exc) or type(exc).__name__, json_mode=json_mode)
    return 2 if code in _INPUT_ERRORS else 1


def main(argv: Sequence[str] | None = None) -> int:
    raw = list(sys.argv[1:] if argv is None else argv)
    return run_cli(lambda: _main(raw))


if __name__ == "__main__":
    sys.exit(main())
