"""Human and machine output for the notes command."""

from __future__ import annotations

import json
import math
import os
import re
import sys
from textwrap import indent
from typing import Any


def clean_text(text: str) -> str:
    return re.sub(r"[\ud800-\udfff]", "\ufffd", text)


def _clean(value: Any) -> Any:  # noqa: PLR0911
    if isinstance(value, float) and not math.isfinite(value):
        return None
    if isinstance(value, str):
        return clean_text(value)
    if isinstance(value, dict):
        return {_clean(k): _clean(v) for k, v in value.items()}
    if isinstance(value, (tuple, list)):
        return [_clean(v) for v in value]
    if hasattr(value, "model_dump"):
        return _clean(value.model_dump(mode="json"))
    if value is None or isinstance(value, (bool, float, int)):
        return value
    return clean_text(str(value))


class Printer:
    def __init__(
        self, *, json_output: bool = False, quiet: bool = False, no_color: bool = False
    ) -> None:
        self.json_output = json_output
        self.quiet = quiet
        self.color = not no_color and "NO_COLOR" not in os.environ and sys.stdout.isatty()

    def note(self, text: str) -> None:
        if not self.quiet:
            print(clean_text("notes: " + text), file=sys.stderr)

    def _heading(self, text: str) -> str:
        return f"\033[1m{text}\033[0m" if self.color else text

    def _note(self, note: dict, score: float | None = None) -> str:
        title = self._heading(str(note.get("title", "")))
        prefix = f"{score:.3f}  " if score is not None else ""
        meta = [note.get("category"), *(f"#{tag}" for tag in note.get("tags") or [])]
        lines = [f"{prefix}{title}  {note.get('id', '')}".rstrip()]
        if any(meta):
            lines.append("  " + " ".join(filter(None, meta)))
        if note.get("content") is not None:
            lines.extend(("", note["content"]))
        elif note.get("excerpt"):
            lines.append(indent(note["excerpt"], "  "))
        return "\n".join(lines)

    def _text(self, value: Any) -> str:  # noqa: PLR0911
        if isinstance(value, list):
            return "\n".join(self._text(item) for item in value) or "(none)"
        if not isinstance(value, dict):
            return str(value) if value is not None else "-"
        if "title" in value and "id" in value:
            return self._note(value)
        if "note" in value and "score" in value:
            return self._note(value["note"], value["score"])
        if value.get("dry_run"):
            header = f"Preview: {value['affected_count']} note(s). Pass --apply to write changes."
            return f"{header}\n{self._text(value['affected_notes'])}"
        if "count" in value and ("name" in value or "path" in value):
            name = value["name"] if "name" in value else value.get("path")
            return f"{value['count']:>5}  {name}"
        lines = []
        for key, field in value.items():
            label = self._heading(f"{key}:")
            text = self._text(field)
            lines.append(f"{label}\n{indent(text, '  ')}" if "\n" in text else f"{label} {text}")
        return "\n".join(lines)

    def emit(self, value: Any) -> None:
        value = _clean(value)
        if isinstance(value, list) and any(
            isinstance(v, dict) and v.get("degraded") for v in value
        ):
            self.note("embedding service unavailable; showing keyword results only")
        if self.json_output:
            print(json.dumps(value, ensure_ascii=False, allow_nan=False))
        elif value == []:
            self.note("no results")
        else:
            print(self._text(value))
