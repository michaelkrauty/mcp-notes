"""Note service for mcp-notes.

Orchestrates note operations across store, git, indexer, and integrity manager.
"""

from __future__ import annotations

import logging
from dataclasses import dataclass, field
from pathlib import Path
from typing import TYPE_CHECKING, Any
from uuid import UUID

from mcp_notes.settings import settings
from mcp_notes.storage.filesystem import Note, NoteNotFoundError
from mcp_notes.storage.slugify import slugify_category_path

if TYPE_CHECKING:
    from mcp_notes.facts import SourceIntegrityManager
    from mcp_notes.indexing.indexer import NoteIndexer
    from mcp_notes.models import NoteSummary
    from mcp_notes.storage.filesystem import NoteStore
    from mcp_notes.storage.git import GitManager

logger = logging.getLogger(__name__)


class _VersioningError(Exception):
    """A required Git checkpoint or deletion commit failed."""


@dataclass
class NoteOperationResult:
    """Result of a note operation."""

    success: bool
    note: Note | None = None
    error_code: str | None = None
    error_message: str | None = None
    metadata: dict[str, Any] = field(default_factory=dict)

    def to_dict(self) -> dict[str, Any]:
        """Convert to dict for API response."""
        if self.success and self.note:
            return self.note.model_dump(mode="json")
        return {
            "error_code": self.error_code,
            "message": self.error_message,
            **({"details": self.metadata} if self.metadata else {}),
        }


def _saved(note: Note, commit: str | None) -> NoteOperationResult:
    if settings.git_enabled and commit is None:
        return NoteOperationResult(
            success=False,
            note=note,
            error_code="internal_error",
            error_message=f"Saved note {note.id} but failed to commit it to Git",
            metadata={"id": str(note.id), "path": str(note.path)},
        )
    return NoteOperationResult(success=True, note=note)


def _checkpoint(git: GitManager, note_id: UUID, path: Path, title: str) -> None:
    if settings.git_enabled and git.checkpoint(note_id, title, path) is None:
        raise _VersioningError(f"Cannot save the current version of note {note_id} to Git")


def _check_category(store: NoteStore, git: GitManager, category: str | None) -> None:
    if settings.git_enabled and category:
        git.check_directory(store.notes_dir / slugify_category_path(category))


def save_update(
    store: NoteStore,
    git: GitManager,
    note_id: UUID,
    *,
    title: str | None = None,
    content: str | None = None,
    tags: list[str] | None = None,
    category: str | None = None,
    expected: NoteSummary | None = None,
) -> NoteOperationResult:
    """Save and version one change. Callers reindex saved files individually or in bulk."""
    old_path = None

    def checkpoint(path: Path, old_title: str) -> None:
        nonlocal old_path
        old_path = path  # Resolved under the note lock, after any external move.
        _check_category(store, git, category)
        _checkpoint(git, note_id, path, old_title)

    try:
        note = store.update(
            note_id=note_id,
            title=title,
            content=content,
            tags=tags,
            category=category,
            before_update=checkpoint,
            expected=expected,
        )
    except (_VersioningError, OSError) as e:
        return NoteOperationResult(False, error_code="internal_error", error_message=str(e))
    except NoteNotFoundError:
        return NoteOperationResult(
            success=False,
            error_code="note_not_found",
            error_message=f"Note not found: {note_id}",
        )

    try:
        new_path = store.get_note_path(note_id)
        if old_path and new_path and old_path != new_path:
            commit = git.commit_move(old_path, new_path, note.title)
        else:
            commit = git.commit_update(note_id, note.title, path=new_path)
    except OSError as e:
        # The Git lock can time out after the store has already published the edit.
        logger.warning(f"Failed to commit note {note_id}: {e}")
        commit = None
    return _saved(note, commit)


class NoteService:
    """Orchestrates note operations with proper coordination.

    This service ensures that:
    - Notes are properly persisted to filesystem
    - Git commits track all changes
    - Search index stays synchronized
    - Fact source integrity is maintained

    Git failures are reported separately from best-effort indexing and
    source notifications. A saved file can outlive a failed commit.
    """

    def __init__(
        self,
        store: NoteStore,
        git: GitManager,
        indexer: NoteIndexer,
        integrity: SourceIntegrityManager,
    ):
        """Initialize the note service.

        Args:
            store: NoteStore for filesystem operations
            git: GitManager for version control
            indexer: NoteIndexer for search index
            integrity: SourceIntegrityManager for fact source tracking
        """
        self._store = store
        self._git = git
        self._indexer = indexer
        self._integrity = integrity

    async def create(
        self,
        title: str,
        content: str,
        tags: list[str] | None = None,
        category: str | None = None,
    ) -> NoteOperationResult:
        """Create a new note.

        Coordinates:
        1. Create note in filesystem (generates UUID)
        2. Commit to git
        3. Index for search

        Args:
            title: Note title
            content: Note body content (markdown)
            tags: Optional list of tags
            category: Optional category path

        Returns:
            NoteOperationResult with created note or error
        """
        try:
            _check_category(self._store, self._git, category)
        except OSError as e:
            return NoteOperationResult(False, error_code="internal_error", error_message=str(e))

        # Create note in store
        note = self._store.create(
            title=title,
            content=content,
            tags=tags,
            category=category,
        )

        try:
            note_path = self._store.get_note_path(note.id)
            commit = self._git.commit_create(note.id, note.title, path=note_path)
        except OSError as e:
            logger.warning(f"Failed to commit note {note.id}: {e}")
            commit = None

        # Index for search (non-fatal if fails)
        await self._safe_index(note.id)

        return _saved(note, commit)

    async def update(
        self,
        note_id: UUID,
        title: str | None = None,
        content: str | None = None,
        tags: list[str] | None = None,
        category: str | None = None,
    ) -> NoteOperationResult:
        """Update an existing note.

        Coordinates:
        1. Track old path for move detection
        2. Update note in filesystem
        3. Git commit (move or update)
        4. Re-index for search
        5. Mark fact sources as modified (if content changed)

        Args:
            note_id: Note UUID
            title: New title (optional)
            content: New content (optional)
            tags: New tags (optional)
            category: New category (optional)

        Returns:
            NoteOperationResult with updated note or error
        """
        result = save_update(
            self._store,
            self._git,
            note_id,
            title=title,
            content=content,
            tags=tags,
            category=category,
        )
        if result.note is not None:
            await self._safe_index(note_id)
            if content is not None:
                self._safe_mark_modified(note_id)
        return result

    async def delete(
        self,
        note_id: UUID,
    ) -> NoteOperationResult:
        """Delete a note.

        Coordinates:
        1. Remove from search index
        2. Checkpoint external edits before deleting the file under the note lock
        3. Commit the deletion or restore the file and repair search
        4. Mark fact sources as deleted

        The note remains recoverable from git history.

        Args:
            note_id: Note UUID

        Returns:
            NoteOperationResult indicating success or error
        """
        try:
            # Get note info for commit message
            note = self._store.read(note_id)

            # The path and contents may have changed during the await. Use
            # the version under the store's UUID lock, never the earlier hint.
            def record_deletion(path: Path, title: str) -> None:
                if settings.git_enabled and self._git.commit_delete(note_id, title, path) is None:
                    raise _VersioningError(f"Cannot record deletion of note {note_id} in Git")

            try:
                await self._safe_delete_index(note_id)
                self._store.delete(
                    note_id,
                    before_delete=lambda path, title: _checkpoint(self._git, note_id, path, title),
                    after_delete=record_deletion,
                )
            except BaseException:
                # Re-read the current file, not the version from before the await.
                await self._safe_index(note_id)
                raise

            # Mark fact sources as deleted
            self._safe_mark_deleted(note_id)

            return NoteOperationResult(
                success=True,
                metadata={"deleted_id": str(note_id), "title": note.title},
            )

        except (_VersioningError, OSError) as e:
            return NoteOperationResult(False, error_code="internal_error", error_message=str(e))
        except NoteNotFoundError:
            return NoteOperationResult(
                success=False,
                error_code="note_not_found",
                error_message=f"Note not found: {note_id}",
            )

    async def _safe_index(self, note_id: UUID) -> None:
        """Index note, logging errors but not failing operation."""
        try:
            await self._indexer.index_note(
                note_id, retry_timeout=settings.interactive_retry_timeout
            )
        except Exception as e:
            logger.warning(f"Failed to index note {note_id}: {e}")

    async def _safe_delete_index(self, note_id: UUID) -> None:
        """Delete note from index, logging errors but not failing."""
        try:
            await self._indexer.delete_note_index(note_id)
        except Exception as e:
            logger.warning(f"Failed to delete index for note {note_id}: {e}")

    def _safe_mark_modified(self, note_id: UUID) -> None:
        """Mark fact sources as modified, logging errors but not failing."""
        try:
            count = self._integrity.mark_note_modified(note_id)
            if count > 0:
                logger.info(f"Marked {count} fact sources as modified for note {note_id}")
        except Exception as e:
            logger.warning(f"Failed to mark fact sources as modified: {e}")

    def _safe_mark_deleted(self, note_id: UUID) -> None:
        """Mark fact sources as deleted, logging errors but not failing."""
        try:
            count = self._integrity.mark_note_deleted(note_id)
            if count > 0:
                logger.info(f"Marked {count} fact sources as deleted for note {note_id}")
        except Exception as e:
            logger.warning(f"Failed to mark fact sources as deleted: {e}")
