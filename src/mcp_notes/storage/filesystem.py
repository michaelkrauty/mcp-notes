"""Filesystem operations for notes with nested folder structure."""

import logging
import os
import re
import threading
from collections.abc import Callable, Iterator
from contextlib import suppress
from datetime import UTC, datetime
from pathlib import Path
from stat import S_IMODE
from uuid import UUID, uuid4

from mcp_notes.constants import normalize_tag
from mcp_notes.models import Note, NoteSummary
from mcp_notes.settings import settings
from mcp_notes.storage.fileops import (
    NoteTooLargeError,
    check_note_size,
    normalize_newlines,
    read_note_bytes,
    read_note_text,  # noqa: F401  Imported from here by the embedding migration
)
from mcp_notes.storage.fileops import atomic_write as _atomic_write
from mcp_notes.storage.fileops import file_lock as _file_lock
from mcp_notes.storage.parser import (
    ParsedNote,
    extract_inline_links,
    parse_note,
    read_parsed_note,
    serialize_note,
    update_note,
)
from mcp_notes.storage.slugify import (
    build_filename,
    extract_uuid_from_filename,
    slugify_category_path,
)
from mcp_notes.storage.uuid_index import UUIDIndex

logger = logging.getLogger(__name__)

_UUID_PATTERN = re.compile(
    rb"[0-9a-fA-F]{8}-[0-9a-fA-F]{4}-[0-9a-fA-F]{4}-[0-9a-fA-F]{4}-[0-9a-fA-F]{12}"
)


def _read_note_prefix(path: Path) -> tuple[bytes, bool]:
    """Read at most max_note_size_kb of a file, and whether more of it was left unread."""
    limit = settings.max_note_size_kb * 1024
    with path.open("rb") as f:
        data = f.read(limit + 1)
    return data[:limit], len(data) > limit


class NoteNotFoundError(Exception):
    """Raised when a note is not found."""

    pass


class PathTraversalError(Exception):
    """Raised when a path traversal attempt is detected."""

    pass


def _safe_rglob(directory: Path, pattern: str) -> Iterator[Path]:
    """
    Safely iterate over files, skipping symlinks and paths outside container.

    Security: Blocks symlink-based path traversal attacks by:
    1. Checking is_symlink() BEFORE following/resolving paths
    2. Verifying resolved paths stay within the container directory

    Args:
        directory: Base directory to search
        pattern: Glob pattern (e.g., "*.md")

    Yields:
        Safe, validated paths only (no symlinks, within container)
    """
    if not directory.exists():
        return

    container_resolved = directory.resolve()

    for path in directory.rglob(pattern):
        # Security: Skip symlinks entirely (prevents symlink-based escapes)
        if path.is_symlink():
            logger.debug(f"Skipping symlink: {path}")
            continue

        # Security: Verify resolved path stays within container
        try:
            resolved = path.resolve()
            if not resolved.is_relative_to(container_resolved):
                logger.warning(f"Skipping path outside container: {path}")
                continue
        except OSError:
            logger.debug(f"Skipping unresolvable path: {path}")
            continue

        yield path


class NoteParseError:
    """Details about a failed note parse."""

    def __init__(self, path: Path, error: Exception):
        self.path = path
        self.error = error
        self.error_type = type(error).__name__
        self.message = str(error)

    def to_dict(self) -> dict[str, str]:
        return {"path": str(self.path), "error_type": self.error_type, "message": self.message}

    def __repr__(self) -> str:
        return f"NoteParseError(path={self.path}, error={self.error_type}: {self.message})"


def summarize(parsed: ParsedNote, category: str | None) -> NoteSummary:
    """Convert a ParsedNote to a NoteSummary, given the category from its path."""
    excerpt = parsed.body[: settings.excerpt_length]
    if len(parsed.body) > settings.excerpt_length:
        # Try to break at word boundary
        last_space = excerpt.rfind(" ")
        if last_space > settings.excerpt_length * 0.7:
            excerpt = excerpt[:last_space] + "..."
        else:
            excerpt += "..."

    return NoteSummary(
        id=parsed.id,
        title=parsed.title,
        path=parsed.path,
        tags=parsed.tags,
        category=category,  # From path, not frontmatter
        created=parsed.created,
        modified=parsed.modified,
        excerpt=excerpt,
    )


class NoteStore:
    """
    Filesystem-based note storage with nested folder structure.

    Notes are stored as: $NOTES_DIR/notes/{category_path}/{slug}-{uuid}.md
    Category is derived from folder path, not frontmatter.
    """

    def __init__(self, notes_dir: Path | None = None):
        """
        Initialize note store.

        Args:
            notes_dir: Notes directory (defaults to settings.dir)
        """
        self.base_dir = Path(notes_dir or settings.dir)
        self.notes_dir = self.base_dir / "notes"
        self._locks_dir = self.base_dir / ".locks"
        # Track parsing failures for visibility (protected by lock)
        self._last_parse_errors: list[NoteParseError] = []
        self._parse_errors_lock = threading.Lock()
        # UUID index for fast lookups
        self._uuid_index: UUIDIndex | None = None

    @property
    def uuid_index(self) -> UUIDIndex:
        """Get or create UUID index."""
        if self._uuid_index is None:
            self._uuid_index = UUIDIndex(self.base_dir)
            self._uuid_index.ensure_loaded()
        return self._uuid_index

    def ensure_directories(self) -> None:
        """Ensure required directories exist and index is initialized."""
        self.notes_dir.mkdir(parents=True, exist_ok=True)
        (self.base_dir / ".index").mkdir(exist_ok=True)
        self._locks_dir.mkdir(exist_ok=True)
        # Ensure UUID index is loaded/rebuilt
        self.uuid_index.ensure_loaded()

    def _get_note_lock_path(self, note_id: UUID) -> Path:
        """
        Get lock file path for a note based on its UUID (stable identifier).

        Using UUID-based locks (instead of file-path-based locks) prevents race
        conditions where the file path changes between reading the UUID index
        and acquiring the lock.
        """
        self._locks_dir.mkdir(parents=True, exist_ok=True)
        return self._locks_dir / f"{note_id}.lock"

    # Lock files are deliberately never deleted. There is no such thing as a
    # stale flock: the kernel drops a lock when the holder's descriptor closes,
    # including when the process dies, so an old lock file is simply an unheld
    # one. Age says nothing about whether it is in use, and deleting a file
    # another process is holding breaks mutual exclusion for that note, because
    # the next arrival then locks a brand new inode. The files are empty, and
    # one accumulates per note UUID ever locked, so the directory grows with
    # notes created over time rather than with notes currently present. It is
    # runtime state: excluded from git, and not worth backing up.

    def _note_path(self, note_id: UUID) -> Path:
        """
        Get path for a note file using UUID index.

        Raises:
            NoteNotFoundError: If note not in index
            PathTraversalError: If path is a symlink or escapes notes_dir
        """
        path = self.get_note_path(note_id)
        if path is None:
            raise NoteNotFoundError(f"Note not found in index: {note_id}")
        self._validate_path(path)
        return path

    def _validate_path(self, path: Path) -> None:
        """Only regular note paths below the configured root may be read or written."""
        if not path.is_relative_to(self.notes_dir) or path.suffix != ".md":
            raise PathTraversalError(f"Not a note path: {path}")
        for part in (path, *path.parents):
            if part == self.notes_dir:
                break
            if part.is_symlink():
                raise PathTraversalError(f"Symlinks not allowed: {part}")

        # Defense-in-depth: verify resolved path is within notes_dir
        try:
            resolved = path.resolve(strict=False)
        except OSError as e:
            raise PathTraversalError(f"Cannot resolve path {path}: {e}") from e

        if not resolved.is_relative_to(self.notes_dir.resolve()):
            raise PathTraversalError(f"Path traversal detected: {path} escapes {self.notes_dir}")

    def _current_path(self, note_id: UUID, *, discover: bool = True) -> Path:
        """
        Get the path of an existing note file.

        A file moved or removed outside the store, as by a git checkout, leaves
        the index with a stale path. It is rebuilt then, so a moved note is found
        at its new path and a removed one is reported as missing.

        Raises:
            NoteNotFoundError: If the note has no file
            PathTraversalError: If path is a symlink or escapes notes_dir
        """
        try:
            path = self._note_path(note_id)
        except NoteNotFoundError:
            if not discover or not self.notes_dir.is_dir():
                raise
            # A pull or manual import need not have touched the index at all.
            self.uuid_index.rebuild()
            path = self._note_path(note_id)
        if not path.exists():
            self.uuid_index.rebuild_if_path_missing(note_id)
            path = self._note_path(note_id)
            if not path.exists():
                raise NoteNotFoundError(f"Note not found: {note_id}")
        return path

    def _build_note_path(
        self,
        note_id: UUID,
        title: str,
        category: str | None,
    ) -> Path:
        """
        Build full path for a note from its components.

        Args:
            note_id: Note UUID
            title: Note title (for slug generation)
            category: Category path or None for root

        Returns:
            Full path like notes/work/projects/my-note-{uuid}.md
        """
        filename = build_filename(title, note_id)

        if category:
            # Slugify category path segments
            category_path = slugify_category_path(category)
            return self.notes_dir / category_path / filename
        else:
            # Root level note
            return self.notes_dir / filename

    def _category_from_path(self, path: Path) -> str | None:
        """
        Derive category from file path.

        Args:
            path: Full path to note file

        Returns:
            Category string or None if in root
        """
        try:
            rel_path = path.relative_to(self.notes_dir)
        except ValueError:
            return None

        # Category is the directory part
        parent = rel_path.parent
        if parent == Path("."):
            return None
        return str(parent)

    def _cleanup_empty_folders(self, folder: Path) -> None:
        """
        Remove empty category folders up to notes_dir.

        Args:
            folder: Starting folder to check
        """
        current = folder
        while current != self.notes_dir and current.is_relative_to(self.notes_dir):
            try:
                if current.exists() and current.is_dir():
                    # Check if empty
                    if not any(current.iterdir()):
                        current.rmdir()
                        logger.debug(f"Removed empty folder: {current}")
                    else:
                        break  # Not empty, stop
            except OSError:
                break  # Permission error or similar, stop

            current = current.parent

    def exists(self, note_id: UUID) -> bool:
        """Check if a note exists."""
        return self.locate(note_id) is not None

    def create(
        self,
        title: str,
        content: str,
        tags: list[str] | None = None,
        category: str | None = None,
        note_id: UUID | None = None,
    ) -> Note:
        """
        Create a new note.

        Args:
            title: Note title
            content: Note body content
            tags: Optional tags
            category: Optional category (determines folder location)
            note_id: Optional UUID (generated if not provided)

        Returns:
            Created Note
        """
        self.ensure_directories()

        supplied_id = note_id is not None
        note_id = note_id or uuid4()
        now = datetime.now(UTC)

        # Normalize tags through the single source of truth, deduplicating
        # canonical collisions ("My Tag" and "my-tag" both map to "my-tag") so
        # the stored/returned tags match a subsequent read (which also dedups).
        if tags:
            tags = list(dict.fromkeys(n for n in (normalize_tag(t) for t in tags) if n))

        # Extract inline links from content
        inline_links = extract_inline_links(content)

        # Serialize WITHOUT category in frontmatter
        file_content = serialize_note(
            note_id=note_id,
            title=title,
            body=content,
            tags=tags,
            category=None,  # Category is derived from path, not stored
            links=inline_links if inline_links else None,
            created=now,
            modified=now,
        )

        # Build path based on category
        path = self._build_note_path(note_id, title, category)

        check_note_size(path, len(file_content.encode("utf-8")))
        with _file_lock(self._get_note_lock_path(note_id)):
            if supplied_id:
                # Includes imports and moves not yet recorded by this process.
                self.uuid_index.rebuild()
            if self.uuid_index.exists(note_id) or self.uuid_index.is_reserved(note_id):
                raise FileExistsError(f"Note ID already in use: {note_id}")
            self._validate_path(path)
            path.parent.mkdir(parents=True, exist_ok=True)
            _atomic_write(path, file_content, replace=False, sync_dir=True)
            self.uuid_index.add(note_id, path)

        logger.info(f"Created note: {note_id} - {title} at {path}")

        return Note(
            id=note_id,
            title=title,
            path=path.absolute(),
            content=file_content,
            tags=tags or [],
            category=self._category_from_path(path),
            links=inline_links,
            created=now,
            modified=now,
        )

    def read(self, note_id: UUID) -> Note:
        """
        Read a note by ID.

        Args:
            note_id: Note UUID

        Returns:
            Note with category derived from path

        Raises:
            NoteNotFoundError: If note doesn't exist
            NoteTooLargeError: If note exceeds max_note_size_kb
        """
        path = self._current_path(note_id)

        parsed = read_parsed_note(path, note_id)

        # Derive category from path
        category = self._category_from_path(path)

        return Note(
            id=parsed.id,
            title=parsed.title,
            path=path.absolute(),
            content=parsed.content,
            tags=parsed.tags,
            category=category,  # From path, not frontmatter
            links=parsed.links,
            created=parsed.created,
            modified=parsed.modified,
        )

    def update(
        self,
        note_id: UUID,
        title: str | None = None,
        content: str | None = None,
        tags: list[str] | None = None,
        category: str | None = None,
        *,
        before_update: Callable[[Path, str], None] | None = None,
        expected: NoteSummary | None = None,
    ) -> Note:
        """
        Update an existing note.

        If title or category changes, the file will be moved to a new location.
        Uses UUID-based locking to prevent race conditions from concurrent updates.

        Args:
            note_id: Note UUID
            title: New title (optional, triggers rename if changed)
            content: New body content (optional)
            tags: New tags (optional, pass empty list to clear)
            category: New category (optional, triggers move if changed)
            before_update: Checkpoint the current file under the note lock, or raise to abort
            expected: Require metadata used to compute a bulk edit to still match

        Returns:
            Updated Note

        Raises:
            NoteNotFoundError: If note doesn't exist
            NoteTooLargeError: If the stored note exceeds max_note_size_kb
            TimeoutError: If unable to acquire file lock
        """
        # Lock on UUID (stable) BEFORE reading path (unstable) to prevent race condition
        # where another thread moves the note between reading the path and acquiring the lock
        note_lock_path = self._get_note_lock_path(note_id)
        with _file_lock(note_lock_path):
            # NOW read path from UUID index (inside lock, so path is stable)
            old_path = self._current_path(note_id)
            original = read_note_bytes(old_path)
            parsed = read_parsed_note(old_path, note_id)
            if expected is not None and (
                (tags is not None and expected.tags != parsed.tags)
                or (
                    category is not None and expected.category != self._category_from_path(old_path)
                )
            ):
                raise OSError(f"Note metadata changed during bulk update: {old_path}")

            # Determine new values
            new_title = title if title is not None else parsed.title

            if tags is not None:
                new_tags = list(dict.fromkeys(n for n in (normalize_tag(t) for t in tags) if n))
            else:
                new_tags = parsed.tags

            # Extract inline links from the body. When the body content is not
            # being replaced (content is None), also preserve any frontmatter
            # `links` that were not authored inline -- e.g. on a hand-edited or
            # imported note. The read side treats frontmatter links as live
            # edges, so rebuilding from the body alone would silently drop them
            # on an unrelated tags/title/category update.
            inline_links = extract_inline_links(parsed.body if content is None else content)
            if content is None:
                inline_links = list(dict.fromkeys(inline_links + parsed.links))

            # Update modified timestamp
            now = datetime.now(UTC)

            file_content = update_note(
                original.decode("utf-8"),
                title=new_title,
                body=content,
                tags=new_tags,
                links=inline_links,
                modified=now,
            )

            # Keep a hand-edited filename and directory unless asked to change them.
            new_path = old_path
            if title is not None and title != parsed.title:
                new_path = new_path.with_name(build_filename(title, note_id))
            if category is not None:
                new_path = self.notes_dir / slugify_category_path(category) / new_path.name
            check_note_size(new_path, len(file_content.encode("utf-8")))
            if before_update is not None:
                before_update(old_path, parsed.title)
            if read_note_bytes(old_path) != original:
                raise OSError(f"Note changed during update: {old_path}")

            if old_path != new_path:
                self._validate_path(new_path)
                new_path.parent.mkdir(parents=True, exist_ok=True)
                mode = S_IMODE(old_path.stat().st_mode)
                _atomic_write(new_path, file_content, replace=False, sync_dir=True, mode=mode)
                try:
                    old_path.unlink()
                except OSError:
                    # Do not leave two live files claiming the same UUID.
                    new_path.unlink()
                    raise

                # Cleanup empty folders
                self._cleanup_empty_folders(old_path.parent)

                # Update index
                self.uuid_index.add(note_id, new_path)

                logger.info(f"Moved note: {note_id} from {old_path} to {new_path}")
            else:
                # Update in place
                _atomic_write(old_path, file_content, sync_dir=True)
                logger.info(f"Updated note: {note_id} - {new_title}")

            return Note(
                id=note_id,
                title=new_title,
                path=new_path.absolute(),
                content=normalize_newlines(file_content),  # As a later read returns it
                tags=new_tags,
                category=self._category_from_path(new_path),
                links=inline_links,
                created=parsed.created,
                modified=now,
            )

    def delete(
        self,
        note_id: UUID,
        *,
        before_delete: Callable[[Path, str], None] | None = None,
        after_delete: Callable[[Path, str], None] | None = None,
        mark_deleted: Callable[[UUID], int] | None = None,
    ) -> bool:
        """
        Delete a note.

        Uses UUID-based locking to prevent race conditions with concurrent updates.

        Args:
            note_id: Note UUID
            before_delete: Checkpoint the current file under the note lock, or raise to abort
            after_delete: Record the removal under the same lock, or raise to undo it
            mark_deleted: Invalidate citations after success, retrying on the next index

        Returns:
            True if deleted

        Raises:
            NoteNotFoundError: If note doesn't exist
        """
        # Lock on UUID (stable) BEFORE reading path (unstable) to prevent race condition
        note_lock_path = self._get_note_lock_path(note_id)
        with _file_lock(note_lock_path):
            path = self._current_path(note_id)
            # Keep the exact bytes, including the original line endings, for rollback.
            original = read_note_bytes(path) if before_delete or after_delete else None
            mode = S_IMODE(path.stat().st_mode)
            parsed = read_parsed_note(path, note_id)
            if before_delete is not None:
                before_delete(path, parsed.title)
            marker = self.uuid_index.index_dir / f"{note_id}.deleting"
            try:
                with self.uuid_index.reserve_deletion(note_id, path):
                    if mark_deleted is not None:
                        _atomic_write(marker, str(path.relative_to(self.notes_dir)), sync_dir=True)
                    if original is not None and read_note_bytes(path) != original:
                        raise OSError(f"Note changed during deletion: {path}")
                    path.unlink()
            except BaseException:
                if mark_deleted is not None:
                    marker.unlink(missing_ok=True)
                self.uuid_index.rebuild()
                raise
            if after_delete is not None:
                try:
                    after_delete(path, parsed.title)
                except BaseException:
                    # A writer outside the store may already have recreated it.
                    assert original is not None
                    self._validate_path(path)
                    with suppress(FileExistsError):
                        _atomic_write(
                            path, original.decode(), replace=False, sync_dir=True, mode=mode
                        )
                    if mark_deleted is not None:
                        marker.unlink(missing_ok=True)
                    # Do not register a foreign or incomplete replacement as ours.
                    with suppress(OSError, ValueError, NoteTooLargeError):
                        read_parsed_note(path, note_id)
                        # Drop the deletion reservation on rollback unless there
                        # really is another claimant. A later rename must work.
                        self.uuid_index.rebuild()
                    raise

            if mark_deleted is not None:
                self._finish_deletion(marker, note_id, mark_deleted)
            # Cleanup empty folders
            self._cleanup_empty_folders(path.parent)

            logger.info(f"Deleted note: {note_id}")
            return True

    @staticmethod
    def _finish_deletion(marker: Path, note_id: UUID, mark_deleted: Callable[[UUID], int]) -> None:
        try:
            mark_deleted(note_id)
            marker.unlink()
        except Exception as e:
            logger.warning(f"Could not mark citations of deleted note {note_id}: {e}")

    def retry_deleted_sources(self, mark_deleted: Callable[[UUID], int]) -> None:
        """Replay only this root's unfinished deletions, never absence alone."""
        for marker in (self.base_dir / ".index").glob("*.deleting"):
            try:
                note_id = UUID(marker.stem)
                with _file_lock(self._get_note_lock_path(note_id)):
                    if not marker.is_file() or marker.is_symlink():
                        continue
                    path = self.notes_dir / marker.read_text()
                    self._validate_path(path)
                    self.notes_dir.stat()
                    try:
                        # Another note may have taken the path since.
                        present = read_parsed_note(path).id == note_id
                    except FileNotFoundError:
                        present = False
                    if present or self.locate(note_id) is not None:
                        # Interrupted before unlink, rolled back or already restored.
                        marker.unlink()
                    else:
                        self._finish_deletion(marker, note_id, mark_deleted)
            except Exception as e:
                logger.warning(f"Could not reconcile note deletion {marker}: {e}")

    def list_all(self) -> list[NoteSummary]:
        """List all notes as summaries, tracking parse errors like iter_all."""
        return [summarize(parsed, category) for parsed, category in self.iter_all()]

    def iter_all(self) -> Iterator[tuple[ParsedNote, str | None]]:
        """
        Iterate over all notes as (ParsedNote, category) tuples.

        Files that cannot be read or parsed are skipped. After iteration
        completes, get_parse_errors() returns them. Symlinks are skipped for
        security (prevents path traversal attacks).

        Files that did not come from this store, as from a git pull, are added
        to the UUID index then, so that every listed note can also be read.

        Yields:
            Tuple of (ParsedNote, category) for each note file
        """
        parse_errors: list[NoteParseError] = []
        refreshed = False

        # Security: Use _safe_rglob to skip symlinks and escaped paths
        for path in _safe_rglob(self.notes_dir, "*.md"):
            try:
                parsed = read_parsed_note(path)
                known = self.uuid_index.get_path(parsed.id)
                if (
                    not refreshed
                    and known != path
                    and (
                        known is None
                        or not known.exists()
                        or not self.uuid_index.is_reserved(parsed.id)
                    )
                ):
                    # Discover under the index lock, never replay a stale path
                    # after yielding to a caller that might move or delete it.
                    self.uuid_index.rebuild()
                    refreshed = True
                    known = self.uuid_index.get_path(parsed.id)
                if known != path:
                    raise ValueError(f"Conflicting note ID {parsed.id} in {path}")
            except Exception as e:
                parse_errors.append(NoteParseError(path, e))
                logger.warning(f"Failed to parse {path}: {e}")
                continue
            parsed.path = path.absolute()
            yield parsed, self._category_from_path(path)

        with self._parse_errors_lock:
            self._last_parse_errors = parse_errors
        if parse_errors:
            logger.error(
                f"Failed to parse {len(parse_errors)} note(s). Use get_parse_errors() for details."
            )

    def note_ids_on_disk(self) -> set[UUID]:
        """
        Get the UUID of every note file under notes_dir, whether or not it parses.

        Unlike iter_all, nothing is skipped silently, so an unreadable note is
        never mistaken for a deleted one. A file counts for the UUID in its
        name. A file named otherwise counts for its parsed id, or, if it does
        not parse, for every UUID its text mentions. Only the first
        max_note_size_kb of a file is read; a larger file whose id cannot be
        parsed from that much fails the scan rather than going uncounted.
        Symlinked directories are not descended, as in iter_all.

        Returns:
            Set of note UUIDs with a markdown file on disk

        Raises:
            OSError: If notes_dir is missing, any part of it cannot be read, or
                an oversized note cannot be identified within the size limit
        """

        def on_error(error: OSError) -> None:
            raise error

        note_ids: set[UUID] = set()
        for directory, _, files in os.walk(self.notes_dir, onerror=on_error):
            for name in files:
                if not name.endswith(".md"):
                    continue
                note_id = extract_uuid_from_filename(name)
                if note_id is not None:
                    note_ids.add(note_id)
                    continue
                path = Path(directory) / name
                if path.is_symlink():
                    continue
                content, truncated = _read_note_prefix(path)
                # A cut-off prefix may end inside a multibyte character.
                errors = "ignore" if truncated else "strict"
                try:
                    note_ids.add(parse_note(content.decode("utf-8", errors=errors)).id)
                except Exception as e:
                    if truncated:
                        # UUIDs in a cut-off prefix may not include the note's own
                        # id, which could then pass for deleted.
                        raise OSError(
                            f"Cannot identify {path} from its first {settings.max_note_size_kb} KB"
                        ) from e
                    note_ids.update(
                        UUID(match.decode()) for match in _UUID_PATTERN.findall(content)
                    )
        return note_ids

    def get_parse_errors(self) -> list[NoteParseError]:
        """
        Get parse errors from the last list_all() or iter_all() operation.

        Returns:
            List of NoteParseError objects with details about failures
        """
        with self._parse_errors_lock:
            return self._last_parse_errors.copy()

    def get_summary(self, note_id: UUID) -> NoteSummary:
        """Get summary for a single note."""
        path = self._current_path(note_id)
        parsed = read_parsed_note(path, note_id)
        parsed.path = path.absolute()
        return summarize(parsed, self._category_from_path(path))

    def count(self) -> int:
        """Count total notes (excluding symlinks for security)."""
        if not self.notes_dir.exists():
            return 0
        # Security: Use _safe_rglob to skip symlinks
        return sum(1 for _ in _safe_rglob(self.notes_dir, "*.md"))

    def get_note_path(self, note_id: UUID) -> Path | None:
        """
        Get the filesystem path for a note.

        Useful for git operations that need the actual path.

        Args:
            note_id: Note UUID

        Returns:
            Path to note file, or None if not found
        """
        return self.uuid_index.current_path(note_id)

    def locate(self, note_id: UUID) -> Path | None:
        """The absolute path of a note's file, or None if there is none (any more)."""
        try:
            # Search may ask about many IDs belonging to a different store.
            return self._current_path(note_id, discover=False).absolute()
        except (NoteNotFoundError, PathTraversalError):
            return None

    def id_at(self, path: Path) -> UUID | None:
        """The ID of the note in this file, or None if it is not a note of this store."""
        if path.suffix != ".md" or path.is_symlink() or not path.is_file():
            return None
        resolved, root = path.resolve(), self.notes_dir.resolve()
        if not resolved.is_relative_to(root):
            return None
        try:
            note_id = read_parsed_note(path).id
        except (NoteTooLargeError, ValueError):
            return None
        known = self.get_note_path(note_id)
        if (
            known is None
            or not known.exists()
            or (known.resolve() != resolved and not self.uuid_index.is_reserved(note_id))
        ):
            # Remember a rejected copy too, so losing the original later cannot
            # turn that copy into an apparent external rename.
            self.uuid_index.rebuild()
            known = self.uuid_index.get_path(note_id)
        if known is None or known.resolve() != resolved:
            # The ID would lead to the other file, such as the original of a copy or hard link
            logger.warning(f"{path} has the same note ID as {known}")
            return None
        return note_id
