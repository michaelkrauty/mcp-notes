"""Data models for mcp-notes."""

from datetime import datetime
from pathlib import Path
from uuid import UUID

from pydantic import BaseModel, ConfigDict, Field


class _Model(BaseModel):
    # A CLI process typically needs just one or two of these schemas.
    model_config = ConfigDict(defer_build=True)


class Note(_Model):
    """Full note representation."""

    id: UUID
    title: str
    path: Path | None = None  # Absolute path of its file
    content: str
    tags: list[str] = Field(default_factory=list)
    category: str | None = None
    links: list[UUID] = Field(default_factory=list)
    created: datetime
    modified: datetime


class NoteSummary(_Model):
    """Lightweight note summary for listings."""

    id: UUID
    title: str
    path: Path | None = None  # Absolute path of its file
    tags: list[str] = Field(default_factory=list)
    category: str | None = None
    created: datetime
    modified: datetime
    excerpt: str = ""  # First N chars of content


class SearchResult(_Model):
    """Search result with relevance info."""

    note: NoteSummary
    score: float
    highlights: list[str] = Field(default_factory=list)  # Matching snippets
    result_type: str = "note"  # "note", "chunk", "glossary" or "fact"


class SearchResults(list[SearchResult]):
    """Results, best first."""

    degraded = False  # True if only keywords were compared, as there was no embedding service


class NoteVersion(_Model):
    """Git version information for a note."""

    commit_sha: str
    timestamp: datetime
    message: str
    author: str


class NoteLinks(_Model):
    """Link analysis for a note."""

    outgoing: list[NoteSummary] = Field(default_factory=list)
    incoming: list[NoteSummary] = Field(default_factory=list)  # Backlinks
    broken: list[UUID] = Field(default_factory=list)


class IndexStatus(_Model):
    """Indexing status information."""

    total_notes: int
    indexed_notes: int
    last_indexed: datetime | None = None
    index_healthy: bool
    error: str | None = None  # Why indexing ended before every note was tried
    parse_errors: int = 0  # Files that were left out, as they are no valid notes
    parse_error_details: list[dict[str, str]] = Field(default_factory=list)  # The first of them


class BrokenLink(_Model):
    """Broken link reference."""

    source_note_id: UUID
    source_note_title: str
    broken_target_id: UUID


class NoteChunk(_Model):
    """Chunk of a note for indexing."""

    note_id: UUID
    chunk_index: int
    content: str
    section_title: str | None = None
    start_line: int
    end_line: int
    start_char: int = 0
    end_char: int = 0
