"""UUID-to-path index for fast note lookups."""

import json
import logging
import os
import threading
from collections import defaultdict
from collections.abc import Iterable, Iterator, Mapping
from contextlib import contextmanager
from dataclasses import dataclass, field
from pathlib import Path
from typing import NamedTuple
from uuid import UUID

from mcp_notes.storage.fileops import NoteTooLargeError, atomic_write, file_lock
from mcp_notes.storage.parser import read_parsed_note
from mcp_notes.storage.slugify import extract_uuid_from_filename

logger = logging.getLogger(__name__)

# Index filename stored in .index directory
INDEX_FILENAME = "uuid_paths.json"

# Identity of one version of the index file: (device, inode, mtime_ns, ctime_ns, size)
_Signature = tuple[int, int, int, int, int]


class _Change(NamedTuple):
    key: str
    path: str | None  # None removes the mapping.
    deleted_path: str | None = None


def _signature(st: os.stat_result) -> _Signature:
    return (st.st_dev, st.st_ino, st.st_mtime_ns, st.st_ctime_ns, st.st_size)


@dataclass
class _Index:
    paths: dict[str, str] = field(default_factory=dict)
    # For a conflict or a deletion, remember the only path allowed to reclaim
    # the ID. None means competing imports with no established original.
    reserved: dict[str, str | None] = field(default_factory=dict)

    def copy(self) -> "_Index":
        return _Index(self.paths.copy(), self.reserved.copy())


def _apply_changes(mapping: _Index, changes: Iterable[_Change]) -> bool:
    """Apply changes to mapping in order; return whether anything differed."""
    changed = False
    for uuid_str, rel_path, deleted_path in changes:
        if rel_path is None:
            previous = mapping.paths.pop(uuid_str, None)
            if previous is not None or deleted_path is not None:
                # Deletion need not scan the entire tree for unknown copies.
                # The next scan drops the reservation if no claimant remains.
                mapping.reserved[uuid_str] = deleted_path or previous
                changed = True
        elif mapping.paths.get(uuid_str) != rel_path:
            mapping.paths[uuid_str] = rel_path
            if uuid_str in mapping.reserved:
                mapping.reserved[uuid_str] = rel_path
            changed = True
    return changed


class UUIDIndex:
    """
    Maintains UUID-to-path mapping for fast link resolution.

    The index is stored as JSON in .index/uuid_paths.json and maps
    note UUIDs to their relative paths within the notes directory.

    Several processes may share one index file. Every change (add, remove,
    rebuild) is a single transaction under an exclusive flock on
    .index/uuid_paths.json.lock: re-read the map on disk, apply only this
    change, write it atomically (temp file in the same directory, fsync,
    os.replace, fsync the directory), and adopt the result in memory. A
    process therefore never overwrites another's changes with a stale view,
    and readers never see a partially written file.

    Lookups are served from memory. A lookup that misses re-reads the file
    first if it has changed since this instance last loaded or wrote it,
    judged by stat alone, so notes created by another process are found
    without a filesystem scan. Hits are not re-checked: a path another
    process moved is caught by rebuild_if_path_missing when the stale path
    turns out not to exist.
    """

    def __init__(self, base_dir: Path):
        """
        Initialize UUID index.

        Args:
            base_dir: Base notes directory (contains notes/ and .index/)
        """
        self.base_dir = base_dir
        self.notes_dir = base_dir / "notes"
        self.index_dir = base_dir / ".index"
        self.index_path = self.index_dir / INDEX_FILENAME

        # In-memory cache: UUID string -> relative path string. Replaced
        # wholesale, never mutated in place, so lock-free readers always see a
        # complete map.
        self._index = _Index()
        # Changes applied in memory whose write failed; replayed by the next
        # transaction or save()
        self._pending: list[_Change] = []
        # A rebuild whose scan is in memory but was never written. The next
        # transaction scans again under the file lock instead of reading the
        # stale file, and nothing replaces the in-memory map with that file.
        self._rebuild_owed = False
        # Index file as of this instance's last load or write; None if unknown
        self._signature: _Signature | None = None
        # RLock for in-process safety (allows nested calls like rebuild_if_path_missing->rebuild).
        # Cross-process exclusion is the file lock taken by each transaction.
        self._lock = threading.RLock()

    def _read_file(self) -> tuple[_Index, _Signature] | None:
        """
        Read the index file and the signature of the version read.

        Returns:
            (map, signature), or None if the file is missing or unreadable
        """
        try:
            with open(self.index_path, encoding="utf-8") as f:
                # fstat the descriptor actually read: a replace after open
                # cannot pair this content with a newer file's signature
                signature = _signature(os.fstat(f.fileno()))
                data = json.load(f)
        except FileNotFoundError:
            return None
        except (OSError, ValueError) as e:
            logger.warning(f"Failed to load UUID index: {e}")
            return None
        paths = data.get("uuid_paths", {}) if isinstance(data, dict) else None
        reserved = data.get("reserved", {}) if isinstance(data, dict) else None
        if not isinstance(paths, dict) or not isinstance(reserved, dict):
            logger.warning(f"Failed to load UUID index: unexpected structure in {self.index_path}")
            return None
        if any(
            not isinstance(path, str)
            or not path.endswith(".md")
            or "\x00" in path
            or Path(path).is_absolute()
            or ".." in Path(path).parts
            for path in paths.values()
        ) or any(path is not None and not isinstance(path, str) for path in reserved.values()):
            logger.warning(f"Failed to load UUID index: unexpected structure in {self.index_path}")
            return None
        return _Index(paths, reserved), signature

    def _write(self, mapping: _Index) -> None:
        """Atomically replace the index file with mapping. Caller holds the file lock."""
        data = {"uuid_paths": mapping.paths, "reserved": mapping.reserved}
        atomic_write(self.index_path, json.dumps(data, indent=2), sync_dir=True)
        self._signature = _signature(os.stat(self.index_path))
        logger.debug(f"Saved UUID index with {len(mapping.paths)} entries")

    def _persist(self, changes: list[_Change]) -> None:
        """Apply changes under both locks. Do not adopt a failed write."""
        loaded = None if self._rebuild_owed else self._read_file()
        if loaded is None:
            mapping = self._scan() if self._rebuild_owed else self._index.copy()
        else:
            mapping = loaded[0]
        if _apply_changes(mapping, changes) or loaded is None:
            self._write(mapping)
        else:
            self._signature = loaded[1]
        self._index = mapping
        self._pending = []
        self._rebuild_owed = False

    def _commit(self, changes: list[_Change]) -> None:
        """
        Persist changes in one transaction under the cross-process file lock.

        The map is re-read from disk while the lock is held, so changes other
        processes committed since this instance last looked are kept. If the
        file is missing or unreadable, the in-memory map stands in for it. If a
        rebuild is owed, the file is stale instead, so the filesystem is
        scanned afresh under the lock and the changes apply on top of that. If
        locking, scanning or writing fails, the changes are still applied in
        memory and kept pending (and any owed rebuild stays owed) for the next
        transaction or save().
        """
        with self._lock:
            changes = [*self._pending, *changes]
            try:
                with file_lock(self.index_path):
                    self._persist(changes)
            except OSError as e:
                logger.error(f"Failed to save UUID index: {e}")
                mapping = self._index.copy()
                _apply_changes(mapping, changes)
                self._pending = changes
                self._index = mapping

    @contextmanager
    def reserve_deletion(self, note_id: UUID, path: Path) -> Iterator[None]:
        """Persist the original path before unlink, or abort the deletion.

        Keep scanners out until unlink: seeing the original still in place
        would let a rebuild clear the reservation before the file disappears.
        """
        change = _Change(str(note_id), None, str(path.relative_to(self.notes_dir)))
        with self._lock, file_lock(self.index_path):
            self._persist([*self._pending, change])
            yield

    def _reload_if_changed(self) -> bool:
        """
        Re-read the index file if it changed since this instance last loaded or wrote it.

        Costs one stat when nothing changed. A missing or unreadable file
        leaves the in-memory map as it is, and an unreadable version is not
        read again until the file changes once more.

        While a rebuild is owed the file is older than the in-memory scan and
        is never adopted. A change to it means another process could just
        write, so the owed rebuild is retried instead: at most once per
        version of the file, never on every miss.

        Returns:
            True if a newer map was loaded
        """
        with self._lock:
            try:
                current = _signature(os.stat(self.index_path))
            except OSError:
                return False
            if current == self._signature:
                return False
            if self._rebuild_owed:
                self._signature = current
                self._commit([])
                return not self._rebuild_owed
            loaded = self._read_file()
            if loaded is None:
                self._signature = current
                return False
            mapping, self._signature = loaded
            _apply_changes(mapping, self._pending)
            self._index = mapping
            return True

    def load(self) -> None:
        """
        Load index from disk (thread-safe); empty if the file is missing or unreadable.

        While a rebuild is owed the file is stale, so the owed rebuild is
        retried instead; if that fails too, the in-memory scan is kept.
        """
        with self._lock:
            if self._rebuild_owed:
                self._commit([])
                return
            loaded = self._read_file()
            mapping, self._signature = loaded if loaded else (_Index(), None)
            _apply_changes(mapping, self._pending)
            self._index = mapping
            logger.debug(f"Loaded UUID index with {len(mapping.paths)} entries")

    def save(self) -> None:
        """
        Retry persisting changes or a rebuild whose earlier write failed (thread-safe).

        add(), remove() and rebuild() persist themselves, so this does nothing
        unless one of those writes failed. An owed rebuild is retried with a
        fresh scan under the file lock, not by writing the old scan.
        """
        with self._lock:
            if self._pending or self._rebuild_owed:
                self._commit([])

    def _claims(self) -> Iterator[tuple[str, str]]:
        """Use the filename UUID when available, otherwise the note's frontmatter."""
        if not self.notes_dir.exists():
            return

        notes_dir_resolved = self.notes_dir.resolve()

        for md_file in self.notes_dir.rglob("*.md"):
            # Security: Skip symlinks entirely (prevents symlink-based escapes)
            if md_file.is_symlink() or not md_file.is_file():
                continue

            # Security: Verify path is within notes_dir
            try:
                if not md_file.resolve().is_relative_to(notes_dir_resolved):
                    logger.warning(f"Skipping path outside notes_dir: {md_file}")
                    continue
            except OSError:
                logger.debug(f"Skipping unresolvable path: {md_file}")
                continue

            note_id = extract_uuid_from_filename(md_file.name)
            if note_id is None:
                try:
                    note_id = read_parsed_note(md_file).id
                except (ValueError, OSError, NoteTooLargeError) as e:
                    logger.debug(f"Cannot identify {md_file}: {e}")
                    continue
            yield str(note_id), str(md_file.relative_to(self.notes_dir))

    def _scan(self) -> _Index:
        """Follow external renames, but never promote a copy of a known original."""
        previous = self._read_file()
        known = previous[0] if previous else self._index
        if previous:
            _apply_changes(known, self._pending)
        claims: dict[str, list[str]] = defaultdict(list)
        for key, path in self._claims():
            claims[key].append(path)

        mapping = _Index()
        for key, paths in claims.items():
            reserved = known.reserved.get(key)
            if len(paths) == 1 and (reserved is None or reserved == paths[0]):
                mapping.paths[key] = paths[0]
                continue
            original = reserved or known.paths.get(key)
            mapping.reserved[key] = original
            if original is not None and original in paths:
                mapping.paths[key] = original
        return mapping

    def rebuild(self) -> int:
        """
        Scan filesystem and rebuild entire index (thread- and process-safe).

        The filesystem is the source of truth: the scan replaces the whole map
        and any pending changes. It runs under the same file lock as every
        other change, so a change another process commits cannot fall between
        the scan and the write and be lost. If the lock cannot be taken or the
        write fails, the scan still replaces the in-memory map and the rebuild
        stays owed: the next transaction or save() scans again under the lock
        and writes that.

        Security: Symlinks are explicitly skipped to prevent path traversal attacks.

        Returns:
            Number of notes indexed
        """
        with self._lock:
            locked = False
            written = False
            try:
                with file_lock(self.index_path):
                    locked = True
                    mapping = self._scan()
                    try:
                        self._write(mapping)
                        written = True
                    except OSError as e:
                        logger.error(f"Failed to save UUID index: {e}")
            except OSError as e:
                if locked:
                    raise
                logger.error(f"Failed to lock UUID index for rebuild: {e}")
                mapping = self._scan()
            self._pending = []
            self._rebuild_owed = not written
            self._index = mapping
            count = len(mapping.paths)
            logger.info(f"Rebuilt UUID index: {count} notes indexed")
            return count

    def rebuild_if_path_missing(self, note_id: UUID) -> bool:
        """
        Thread-safe rebuild if the given note's path is missing from filesystem.

        This method prevents race conditions where multiple threads simultaneously
        detect a missing file and trigger concurrent rebuilds. Uses RLock to ensure
        only one rebuild occurs. If another process has since written the index,
        it is re-read first, and no scan is done when that explains the missing
        path (the note was moved or removed there).

        Args:
            note_id: UUID of note to check

        Returns:
            True if rebuild was performed, False if not needed
        """
        with self._lock:
            path = self.get_path(note_id)
            if path is None:
                # Not in index - no rebuild needed
                return False
            if path.exists():
                # File exists - no rebuild needed
                return False
            if self._reload_if_changed():
                path = self.get_path(note_id)
                if path is None or path.exists():
                    return False
            # File missing - rebuild (RLock allows nested call to rebuild())
            self.rebuild()
            return True

    def get_path(self, note_id: UUID) -> Path | None:
        """
        Look up path by UUID.

        A miss re-reads the index file if another process has written it.

        Args:
            note_id: Note UUID

        Returns:
            Full path to note file, or None if not found
        """
        rel_path = self.get_relative_path(note_id)
        if rel_path:
            return self.notes_dir / rel_path
        return None

    def current_path(self, note_id: UUID) -> Path | None:
        """Refresh even a cached hit before relying on its identity for a mutation."""
        self._reload_if_changed()
        return self.get_path(note_id)

    def get_relative_path(self, note_id: UUID) -> str | None:
        """
        Look up relative path by UUID.

        A miss re-reads the index file if another process has written it.

        Args:
            note_id: Note UUID

        Returns:
            Relative path from notes_dir, or None if not found
        """
        key = str(note_id)
        rel_path = self._index.paths.get(key)
        if rel_path is None and self._reload_if_changed():
            rel_path = self._index.paths.get(key)
        return rel_path

    def add(self, note_id: UUID, path: Path) -> None:
        """
        Add or update a UUID-to-path mapping and persist it (thread- and process-safe).

        Args:
            note_id: Note UUID
            path: Full path to note file
        """
        self.add_all({note_id: path})

    def add_all(self, paths: Mapping[UUID, Path]) -> None:
        """Add or update several mappings like add(), but in a single transaction."""
        changes: list[_Change] = []
        for note_id, path in paths.items():
            try:
                changes.append(_Change(str(note_id), str(path.relative_to(self.notes_dir))))
            except ValueError:
                logger.error(f"Path {path} is not within notes_dir {self.notes_dir}")
        if changes:
            self._commit(changes)

    def remove(self, note_id: UUID, *, deleted_path: Path | None = None) -> None:
        """
        Remove the mapping for a UUID and persist it (thread- and process-safe).

        The on-disk map is consulted even if this instance does not know the
        UUID, so an entry another process added is removed too.

        Args:
            note_id: Note UUID to remove
            deleted_path: Original path, even if a concurrent scan already lost it
        """
        original = str(deleted_path.relative_to(self.notes_dir)) if deleted_path else None
        self._commit([_Change(str(note_id), None, original)])

    def exists(self, note_id: UUID) -> bool:
        """
        Check if UUID exists in index.

        A miss re-reads the index file if another process has written it.

        Args:
            note_id: Note UUID

        Returns:
            True if UUID is in index
        """
        key = str(note_id)
        return key in self._index.paths or (self._reload_if_changed() and key in self._index.paths)

    def is_reserved(self, note_id: UUID) -> bool:
        """Whether the last scan or deletion recorded a possible conflicting claimant."""
        return str(note_id) in self._index.reserved

    def count(self) -> int:
        """Return number of indexed notes."""
        return len(self._index.paths)

    def ensure_loaded(self) -> None:
        """Ensure index is loaded, rebuilding if empty or missing (thread-safe)."""
        with self._lock:
            if not self._index.paths:
                self.load()
                if not self._index.paths and self.notes_dir.exists():
                    # Index file missing/empty but notes exist - rebuild
                    self.rebuild()
