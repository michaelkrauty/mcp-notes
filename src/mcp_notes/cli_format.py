"""Human and machine output for the notes command."""

from __future__ import annotations

import os
import sys
from textwrap import indent
from typing import Any

from vector_core.cli_utils import emit_json, sanitize_terminal_text, warn_truncated

_ENVELOPE = ("results", "truncated", "notes")


def only_files(found: dict[str, Any]) -> dict[str, Any]:
    """Reduce listed notes to the distinct paths of their files."""
    paths = dict.fromkeys(note["path"] for note in found["results"] if note["path"])
    return {**found, "results": list(paths)}


def _clean(value: Any) -> Any:
    """Make all text in a result safe for a terminal."""
    if isinstance(value, dict):
        return {key: _clean(item) for key, item in value.items()}
    if isinstance(value, (list, tuple)):
        return [_clean(item) for item in value]
    return sanitize_terminal_text(value) if isinstance(value, str) else value


class Printer:
    def __init__(
        self, *, json_output: bool = False, quiet: bool = False, no_color: bool = False
    ) -> None:
        self.json_output = json_output
        self.quiet = quiet
        self.color = not no_color and "NO_COLOR" not in os.environ and sys.stdout.isatty()

    def note(self, text: str) -> None:
        if not self.quiet:
            print(sanitize_terminal_text(f"Note: {text}"), file=sys.stderr, flush=True)

    def emit(self, value: Any, *, ranked: bool = False) -> None:
        """Print a result. Ranked ones are expected to leave out what matches less well."""
        if self.json_output:
            emit_json(value)
            return
        value = _clean(value)
        if not isinstance(value, dict) or not all(key in value for key in _ENVELOPE):
            print(self._text(value))
            return
        results = value["results"]
        texts = [self._text(item) for item in results]
        if extra := {key: item for key, item in value.items() if key not in _ENVELOPE}:
            texts.insert(0, self._text(extra) + "\n")
        if texts:
            print("\n".join(texts))
        if not results:
            self.note("no results")
        for text in value["notes"]:
            self.note(text)
        if value["truncated"] and not ranked and not self.quiet:
            warn_truncated(len(results), hint="use -n for more")

    def _bold(self, text: str) -> str:
        return f"\033[1m{text}\033[0m" if self.color else text

    def _heading(self, item: dict, text: str) -> str:
        """The first line of an item: its score if it was searched for, a name and its ID."""
        score = f"{item['score']:.3f}  " if isinstance(item.get("score"), float) else ""
        return f"{score}{self._bold(text)}  {item.get('id') or ''}".rstrip()

    def _note(self, note: dict) -> str:
        meta = [note.get("category"), *(f"#{tag}" for tag in note.get("tags") or [])]
        details = [" ".join(filter(None, meta)), note.get("path"), note.get("excerpt")]
        text = self._lines(self._heading(note, note["title"]), details)
        # Two notes in full are easier to tell apart with a blank line between them.
        return f"{text}\n\n{note['content']}\n" if note.get("content") is not None else text

    def _entry(self, entry: dict) -> str:
        domain = f" [{entry['domain']}]" if entry.get("domain") else ""
        aliases = f"also: {', '.join(entry['aliases'])}" if entry.get("aliases") else None
        details = [f"{entry['expansion']}{domain}", entry.get("definition"), aliases]
        return self._lines(self._heading(entry, entry["term"]), details)

    def _fact(self, fact: dict) -> str:
        def typed(end: str) -> str:
            kind = fact.get(f"{end}_type")
            return f"{fact[end]} ({kind})" if kind and kind != "entity" else str(fact[end])

        when = [
            f"{word} {fact[key]}"
            for word, key in (("from", "valid_from"), ("to", "valid_to"))
            if fact.get(key)
        ]
        if fact.get("confidence") not in (None, 1.0):
            when.append(f"confidence {fact['confidence']}")
        sources = [
            " ".join(
                filter(
                    None,
                    (
                        "source:",
                        source["source_type"],
                        source.get("source_id") or source.get("source_path"),
                        source.get("location"),
                        "" if source["status"] == "active" else f"({source['status']})",
                    ),
                )
            )
            for source in fact.get("sources") or []
        ]
        triple = f"{typed('subject')} {fact['predicate']} {typed('object')}"
        return self._lines(
            self._heading(fact, triple), [fact.get("context"), " ".join(when), *sources]
        )

    @staticmethod
    def _lines(heading: str, details: list[str | None]) -> str:
        return "\n".join([heading, *(indent(text, "  ") for text in details if text)])

    def _text(self, value: Any) -> str:  # noqa: PLR0911
        if isinstance(value, list):
            return "\n".join(self._text(item) for item in value) or "(none)"
        if not isinstance(value, dict):
            return str(value) if value is not None else "-"
        if "title" in value and "id" in value:
            return self._note(value)
        if "term" in value and "expansion" in value:
            return self._entry(value)
        if "predicate" in value and "subject" in value:
            return self._fact(value)
        if "predicate" in value and "direction" in value:
            arrow = "->" if value["direction"] == "outgoing" else "<-"
            return self._heading(
                value, f"{arrow} {value['predicate']} {value['entity']} ({value['type']})"
            )
        if "entities" in value and "path" in value:
            return self._lines(" - ".join(value["entities"]), [self._text(value["path"])])
        if "commit_sha" in value:
            return f"{value['commit_sha']}  {value['timestamp']}  {value['message']}"
        if value.get("dry_run"):
            header = f"Preview: {value['affected_count']} note(s). Pass --apply to write changes."
            return f"{header}\n{self._text(value['affected_notes'])}"
        if "count" in value and ("name" in value or "path" in value):
            name = value["name"] if "name" in value else value.get("path")
            return f"{value['count']:>5}  {name}"
        lines = []
        for key, field in value.items():
            label = self._bold(f"{key}:")
            text = self._text(field)
            lines.append(f"{label}\n{indent(text, '  ')}" if "\n" in text else f"{label} {text}")
        return "\n".join(lines)
