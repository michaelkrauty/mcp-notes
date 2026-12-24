"""Configuration for mcp-notes via environment variables."""

from pathlib import Path
from typing import ClassVar

from pydantic import Field
from pydantic_settings import BaseSettings, SettingsConfigDict
from vector_core.settings import VectorCoreSettingsMixin


class NotesSettings(VectorCoreSettingsMixin, BaseSettings):
    """Notes-specific settings.

    Inherits vector-core settings (embedding_url, qdrant_url, etc.) via mixin.
    """

    # Selects the [servers] entry of the shared embedding profile file.
    embedding_service_name: ClassVar[str | None] = "mcp-notes"

    model_config = SettingsConfigDict(env_prefix="NOTES_")

    # Storage
    dir: Path = Path.home() / "notes"

    # Git versioning
    git_enabled: bool = True
    git_user_name: str = "Notes MCP"
    git_user_email: str = "notes@localhost"

    # Search defaults
    search_limit_default: int = Field(default=10, ge=1, le=100)
    excerpt_length: int = 200

    # Indexing
    auto_index: bool = True  # Index on startup

    # Tag validation
    max_tag_length: int = 50  # Maximum characters allowed in a tag

    # Chunking thresholds
    max_chunk_chars: int = 80000  # ~20k tokens
    section_overlap_chars: int = 500  # Overlap between sections

    # File size limits (protection against memory exhaustion)
    max_note_size_kb: int = 10240  # 10 MB default limit

    # Collection name prefix for Qdrant
    collection_prefix: str = "notes"

    @property
    def interactive_retry_timeout(self) -> float:
        """Seconds to keep retrying the embedding request of a change someone waits for.

        The change holds the collection lock meanwhile. Bulk indexing uses the
        whole embedding_document_retry_timeout_seconds instead.
        """
        return min(30.0, float(self.embedding_document_retry_timeout_seconds))


settings = NotesSettings()
