"""Markdown + YAML frontmatter parsing."""

import logging
import re
from collections.abc import Sequence
from dataclasses import dataclass
from datetime import UTC, date, datetime
from pathlib import Path
from uuid import UUID

import yaml

from mcp_notes.constants import normalize_tag
from mcp_notes.storage.fileops import normalize_newlines, read_note_text
from mcp_notes.storage.slugify import extract_uuid_from_filename

logger = logging.getLogger(__name__)

# Maximum frontmatter size in bytes (prevents memory exhaustion DoS)
# Default: 64KB - should be more than enough for any reasonable frontmatter
MAX_FRONTMATTER_SIZE = 64 * 1024


class FrontmatterTooLargeError(ValueError):
    """Raised when frontmatter exceeds maximum allowed size."""

    def __init__(self, size: int, max_size: int = MAX_FRONTMATTER_SIZE):
        self.size = size
        self.max_size = max_size
        super().__init__(
            f"Frontmatter too large: {size:,} bytes (max {max_size:,} bytes). "
            f"This limit prevents memory exhaustion attacks."
        )


@dataclass
class ParsedNote:
    """Parsed note with frontmatter and content."""

    id: UUID
    title: str
    content: str
    tags: list[str]
    category: str | None
    links: list[UUID]
    created: datetime
    modified: datetime

    # Raw content for re-serialization
    raw_frontmatter: dict
    body: str  # Content without frontmatter

    path: Path | None = None  # The file it was read from


FRONTMATTER_PATTERN = re.compile(
    r"^---[ \t]*\r?\n(.*?)\r?\n---[ \t]*\r?\n(?:\r?\n)?",
    re.DOTALL,
)


class _NoteLoader(yaml.SafeLoader):
    """Reject duplicate fields rather than silently dropping the first value."""

    def construct_mapping(self, node: yaml.MappingNode, deep: bool = False) -> dict:
        keys: set[str] = set()
        for key, _ in node.value:
            if key.tag == "tag:yaml.org,2002:str":
                if key.value in keys:
                    raise ValueError(f"Invalid YAML frontmatter: duplicate key {key.value!r}")
                keys.add(key.value)
        return super().construct_mapping(node, deep=deep)


def _load_frontmatter(text: str) -> tuple[object, dict[str, object]]:
    """Construct the YAML, and separately the title and tags as they are written.

    YAML reads an unquoted ``1.10``, ``No`` or ``0123`` as a number or boolean,
    which would show the user a title or tag that is not in the file.
    """
    loader = _NoteLoader(text)
    try:
        node = loader.get_single_node()
        data = loader.construct_document(node) if node is not None else None
    finally:
        loader.dispose()

    def source(node: yaml.Node, value: object) -> object:
        if isinstance(node, yaml.ScalarNode) and value is not None:
            return node.value
        return value

    written: dict[str, object] = {}
    if isinstance(node, yaml.MappingNode) and isinstance(data, dict):
        for key, child in node.value:
            if key.value not in ("title", "tags"):
                continue
            value = data[key.value]
            if isinstance(child, yaml.SequenceNode) and isinstance(value, list):
                written[key.value] = [
                    source(*item) for item in zip(child.value, value, strict=True)
                ]
            else:
                written[key.value] = source(child, value)
    return data, written


def read_parsed_note(path: Path, expected_id: UUID | None = None) -> ParsedNote:
    """Require the file, its filename (when canonical) and the lookup to agree."""
    parsed = parse_note(read_note_text(path))
    for claimed in (expected_id, extract_uuid_from_filename(path.name)):
        if claimed is not None and claimed != parsed.id:
            raise ValueError(f"Note ID mismatch in {path}: expected {claimed}, found {parsed.id}")
    return parsed


def parse_note(file_content: str) -> ParsedNote:  # noqa: PLR0912
    """
    Parse a note file with YAML frontmatter.

    Args:
        file_content: Full file content

    Returns:
        ParsedNote with parsed fields

    Raises:
        ValueError: If frontmatter is invalid or missing required fields
    """
    match = FRONTMATTER_PATTERN.match(file_content)
    if not match:
        raise ValueError("Note missing YAML frontmatter (---...---)")

    frontmatter_str = match.group(1)
    body = file_content[match.end() :]

    # Check frontmatter size before parsing (prevents memory exhaustion DoS)
    frontmatter_bytes = len(frontmatter_str.encode("utf-8"))
    if frontmatter_bytes > MAX_FRONTMATTER_SIZE:
        raise FrontmatterTooLargeError(frontmatter_bytes)

    try:
        frontmatter, written = _load_frontmatter(frontmatter_str)
    except yaml.YAMLError as e:
        raise ValueError(f"Invalid YAML frontmatter: {e}") from e

    if not isinstance(frontmatter, dict):
        raise ValueError("Frontmatter must be a YAML mapping")

    # Required fields
    if "id" not in frontmatter:
        raise ValueError("Frontmatter missing required field: id")
    if "title" not in frontmatter:
        raise ValueError("Frontmatter missing required field: title")
    if "created" not in frontmatter:
        raise ValueError("Frontmatter missing required field: created")
    if "modified" not in frontmatter:
        raise ValueError("Frontmatter missing required field: modified")

    # Parse UUID
    try:
        note_id = UUID(str(frontmatter["id"]))
    except ValueError as e:
        raise ValueError(f"Invalid UUID in frontmatter: {e}") from e

    # Parse timestamps
    created = _parse_datetime(frontmatter["created"])
    modified = _parse_datetime(frontmatter["modified"])

    # Parse optional fields
    tags = written.get("tags", frontmatter.get("tags", []))
    if not isinstance(tags, list):
        tags = [tags] if tags else []
    # Normalize through the single source of truth so a hand-edited or imported
    # note file produces the same canonical stored form (lower, spaces to
    # hyphens) the write path uses; otherwise a spaced tag like "My Tag" would
    # parse as "my tag" and never match a "my-tag" tag filter. Drop empties and
    # coalesce duplicates that canonicalization can produce (e.g. "My Tag" and
    # "my-tag" both map to "my-tag"), preserving first-seen order, so a single
    # note is not counted twice by list_tags.
    tags = list(
        dict.fromkeys(n for n in (normalize_tag(str(t)) for t in tags if t is not None) if n)
    )

    category = frontmatter.get("category")
    if category:
        category = str(category).strip()

    # Parse links (list of UUIDs)
    links, _ = _split_links(frontmatter.get("links"))

    return ParsedNote(
        id=note_id,
        title=str(written.get("title", frontmatter["title"])),
        content=file_content,
        tags=tags,
        category=category,
        links=links,
        created=created,
        modified=modified,
        raw_frontmatter=frontmatter,
        body=body,
    )


def _split_links(raw: object) -> tuple[list[UUID], list[object]]:
    """Separate links to notes from anything else the user keeps in that field."""
    links: list[UUID] = []
    others: list[object] = []
    for link in raw if isinstance(raw, list) else [raw] if raw else []:
        try:
            links.append(UUID(str(link)))
        except ValueError:
            others.append(link)
    return links, others


def _parse_datetime(value: str | datetime | date | None) -> datetime:
    """Parse datetime from various formats."""
    if isinstance(value, datetime):
        if value.tzinfo is None:
            return value.replace(tzinfo=UTC)
        return value

    # PyYAML loads an unquoted date-only value (e.g. `created: 2024-01-15`) as a
    # datetime.date, which is the superclass of datetime and so is not matched
    # above. Promote it to midnight UTC, matching the date-only string formats
    # handled below. This must come after the datetime branch.
    if isinstance(value, date):
        return datetime(value.year, value.month, value.day, tzinfo=UTC)

    if isinstance(value, str):
        # Try ISO format
        try:
            dt = datetime.fromisoformat(value.replace("Z", "+00:00"))
            if dt.tzinfo is None:
                dt = dt.replace(tzinfo=UTC)
            return dt
        except ValueError:
            pass

        # Try common formats
        for fmt in [
            "%Y-%m-%d %H:%M:%S",
            "%Y-%m-%d",
            "%Y/%m/%d %H:%M:%S",
            "%Y/%m/%d",
        ]:
            try:
                dt = datetime.strptime(value, fmt)
                return dt.replace(tzinfo=UTC)
            except ValueError:
                continue

    raise ValueError(f"Cannot parse datetime: {value}")


def _dump(fields: dict[str, object], *, flow: bool = False) -> str:
    """Serialize fields as block YAML, optionally with lists in flow style."""
    text: str = yaml.safe_dump(
        fields,
        default_flow_style=None if flow else False,
        allow_unicode=True,
        sort_keys=False,
    )
    return text


def _node_end(node: yaml.Node) -> int:
    """Where a node's text ends; a block list's own mark includes later comments."""
    if isinstance(node, yaml.CollectionNode) and not node.flow_style and node.value:
        last = node.value[-1]
        return _node_end(last[1] if isinstance(last, tuple) else last)
    end: int = node.end_mark.index
    return end


def _replace_fields(text: str, fields: dict[str, object], newline: str) -> str:
    """Replace or add top-level fields in frontmatter text, touching nothing else."""
    root = yaml.compose(text, Loader=_NoteLoader)
    if not isinstance(root, yaml.MappingNode) or root.flow_style:
        raise ValueError("Frontmatter is not a block mapping")
    nodes = {k.value: (k, v) for k, v in root.value if isinstance(k, yaml.ScalarNode)}
    indent = newline + " " * root.start_mark.column
    edits = []
    for name, field in fields.items():
        key, value = nodes.get(name) or (None, nodes["modified"][1])
        flow = key is not None and isinstance(value, yaml.SequenceNode) and bool(value.flow_style)
        new = _dump({name: field}, flow=flow).removesuffix("\n").replace("\n", indent)
        if key is not None:
            start, end = key.start_mark.index, _node_end(value)
            # A block scalar's text includes the line break that ends it.
            end = start + len(text[start:end].rstrip())
        else:
            # Below the timestamp, which every note has and every edit replaces.
            after = re.compile(r"[^\r\n]*").match(text, _node_end(value))
            assert after is not None
            start = end = after.end()
            new = indent + new
        edits.append((start, end, new))
    for start, end, new in sorted(edits, reverse=True):
        text = text[:start] + new + text[end:]
    return text


def _keep_newlines(raw: str, new: str) -> str:
    """Give text derived from ``raw`` the line endings of the lines it kept."""
    if "\r" not in raw:
        return new
    old_lines = re.findall(r"[^\r\n]*(?:\r\n|\r|\n)|[^\r\n]+", raw)
    new_lines = re.findall(r"[^\n]*\n|[^\n]+", new)
    same = [normalize_newlines(line) for line in old_lines]
    limit = min(len(same), len(new_lines))
    head = 0
    while head < limit and same[head] == new_lines[head]:
        head += 1
    tail = 0
    while tail < limit - head and same[-1 - tail] == new_lines[-1 - tail]:
        tail += 1
    middle = "".join(new_lines[head : len(new_lines) - tail])
    if raw.count("\r\n") * 2 > raw.count("\n"):
        middle = re.sub(r"(?<!\r)\n", "\r\n", middle)
    return "".join([*old_lines[:head], middle, *old_lines[len(old_lines) - tail :]])


def update_note(
    raw: str,
    *,
    title: str,
    body: str | None,
    tags: list[str],
    links: list[UUID],
    modified: datetime,
) -> str:
    """
    Edit a note's text, leaving everything that does not change as it was written.

    Falls back to serializing the whole frontmatter where the edited text would
    not read back as intended.

    Args:
        raw: Current file content, with its original line endings
        title: Note title
        body: New body, or None to keep the current one
        tags: Note tags
        links: Linked note UUIDs
        modified: Modification timestamp

    Returns:
        Complete note file content
    """
    parsed = parse_note(normalize_newlines(raw))
    fields: dict[str, object] = {"modified": modified.isoformat()}
    if title != parsed.title:
        fields["title"] = title
    if tags != parsed.tags:
        fields["tags"] = tags
    _, others = _split_links(parsed.raw_frontmatter.get("links"))
    if set(links) != set(parsed.links):
        fields["links"] = [*others, *map(str, links)]
    new_body = parsed.body if body is None else body
    raw_body, newline = new_body, "\n"

    def custom(note: ParsedNote) -> str:
        # Compared as text, since NaN differs from itself and 1 equals True.
        managed = {"title", "tags", "links", "modified"}
        return repr([item for item in note.raw_frontmatter.items() if item[0] not in managed])

    match = FRONTMATTER_PATTERN.match(raw)
    if match is not None:
        newline = "\r\n" if raw[: match.start(1)].endswith("\r\n") else "\n"
        raw_body = raw[match.end() :]
        if body is not None:
            raw_body = _keep_newlines(raw_body, body)
        try:
            frontmatter = _replace_fields(match.group(1), fields, newline)
            closing = raw[match.end(1) : match.end()]
            separated = normalize_newlines(closing).endswith("\n\n")
            if body is not None and body.startswith(("\n", "\r")) and not separated:
                # The reader takes one blank line for the separator.
                closing += newline
            text = raw[: match.start(1)] + frontmatter + closing + raw_body
            result = parse_note(normalize_newlines(text))
            if (
                (result.id, result.title, result.tags) == (parsed.id, title, tags)
                and set(result.links) == set(links)
                and (result.created, result.modified) == (parsed.created, modified)
                and result.body == normalize_newlines(new_body)
                and custom(result) == custom(parsed)
            ):
                return text
        except (LookupError, ValueError, yaml.YAMLError) as e:
            logger.debug(f"Cannot edit frontmatter in place: {e}")

    if normalize_newlines(raw_body) != normalize_newlines(new_body):
        raw_body = new_body
    header = serialize_note(
        note_id=parsed.id,
        title=title,
        body="",
        tags=tags,
        links=[*others, *links],
        created=parsed.created,
        modified=modified,
        extra_frontmatter=parsed.raw_frontmatter,
    )
    return header.replace("\n", newline) + raw_body


def serialize_note(
    note_id: UUID,
    title: str,
    body: str,
    tags: list[str] | None = None,
    category: str | None = None,  # Kept for API compat, but NOT written to frontmatter
    links: Sequence[object] | None = None,
    created: datetime | None = None,
    modified: datetime | None = None,
    *,
    extra_frontmatter: dict | None = None,
) -> str:
    """
    Serialize a note to markdown with YAML frontmatter.

    Note: Category is NOT written to frontmatter - it's derived from folder path.
    The category parameter is kept for API compatibility but is ignored.

    Args:
        note_id: Note UUID
        title: Note title
        body: Note body content (without frontmatter)
        tags: Optional list of tags
        category: IGNORED - kept for API compatibility only
        links: Optional list of linked UUIDs
        created: Creation timestamp (defaults to now)
        modified: Modification timestamp (defaults to now)
        extra_frontmatter: Preserve user fields other than the ones managed here

    Returns:
        Complete note file content
    """
    # Silence unused parameter warning
    _ = category

    now = datetime.now(UTC)
    created = created or now
    modified = modified or now

    frontmatter: dict[str, object] = {
        "id": str(note_id),
        "title": title,
        "created": created.isoformat(),
        "modified": modified.isoformat(),
    }

    if tags:
        frontmatter["tags"] = tags

    # Note: category is NOT written - it's derived from folder path

    if links:
        frontmatter["links"] = [str(link) for link in links]

    if extra_frontmatter:
        for key, value in extra_frontmatter.items():
            if key not in frontmatter and key not in {"tags", "links"}:
                frontmatter[key] = value

    # Serialize YAML
    yaml_str = _dump(frontmatter)
    size = len(yaml_str.removesuffix("\n").encode("utf-8"))
    if size > MAX_FRONTMATTER_SIZE:
        raise FrontmatterTooLargeError(size)

    return f"---\n{yaml_str}---\n\n{body}"


def extract_inline_links(content: str) -> list[UUID]:
    """
    Extract [[uuid]] links from note content.

    Args:
        content: Note content

    Returns:
        List of UUIDs found in [[...]] syntax
    """
    pattern = re.compile(r"\[\[([0-9a-fA-F-]{36})\]\]")
    links = []

    for match in pattern.finditer(content):
        try:
            links.append(UUID(match.group(1)))
        except ValueError:
            pass

    return links
