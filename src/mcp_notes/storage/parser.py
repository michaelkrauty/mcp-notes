"""Markdown + YAML frontmatter parsing."""

import logging
import re
from dataclasses import dataclass
from datetime import UTC, date, datetime
from pathlib import Path
from uuid import UUID

import yaml

from mcp_notes.constants import normalize_tag
from mcp_notes.storage.fileops import read_note_text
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
        frontmatter = yaml.load(frontmatter_str, Loader=_NoteLoader)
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
    tags = frontmatter.get("tags", [])
    if not isinstance(tags, list):
        tags = [tags] if tags else []
    # Normalize through the single source of truth so a hand-edited or imported
    # note file produces the same canonical stored form (lower, spaces to
    # hyphens) the write path uses; otherwise a spaced tag like "My Tag" would
    # parse as "my tag" and never match a "my-tag" tag filter. Drop empties and
    # coalesce duplicates that canonicalization can produce (e.g. "My Tag" and
    # "my-tag" both map to "my-tag"), preserving first-seen order, so a single
    # note is not counted twice by list_tags.
    tags = list(dict.fromkeys(n for n in (normalize_tag(str(t)) for t in tags) if n))

    category = frontmatter.get("category")
    if category:
        category = str(category).strip()

    # Parse links (list of UUIDs)
    raw_links = frontmatter.get("links", [])
    if not isinstance(raw_links, list):
        raw_links = [raw_links] if raw_links else []

    links = []
    for link in raw_links:
        try:
            links.append(UUID(str(link)))
        except ValueError:
            logger.debug(f"Skipping invalid UUID in note links: {link}")

    return ParsedNote(
        id=note_id,
        title=str(frontmatter["title"]),
        content=file_content,
        tags=tags,
        category=category,
        links=links,
        created=created,
        modified=modified,
        raw_frontmatter=frontmatter,
        body=body,
    )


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


def serialize_note(
    note_id: UUID,
    title: str,
    body: str,
    tags: list[str] | None = None,
    category: str | None = None,  # Kept for API compat, but NOT written to frontmatter
    links: list[UUID] | None = None,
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

    frontmatter: dict[str, str | list[str]] = {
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
            if key not in frontmatter and key not in {"tags", "links", "category"}:
                frontmatter[key] = value

    # Serialize YAML
    yaml_str = yaml.safe_dump(
        frontmatter,
        default_flow_style=False,
        allow_unicode=True,
        sort_keys=False,
    )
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
