"""Atomic file writes and cross-process file locks shared by the storage layer."""

import fcntl
import logging
import os
import time
from collections.abc import Iterator
from contextlib import contextmanager, suppress
from pathlib import Path
from stat import S_IMODE
from uuid import uuid4

from mcp_notes.settings import settings

logger = logging.getLogger(__name__)


class NoteTooLargeError(Exception):
    """Raised when a note exceeds the maximum allowed size."""

    def __init__(self, path: Path | str, size_kb: int, max_kb: int):
        self.path = path
        self.size_kb = size_kb
        self.max_kb = max_kb
        super().__init__(
            f"Note too large: {path} is {size_kb} KB (max {max_kb} KB). "
            f"Increase NOTES_MAX_NOTE_SIZE_KB to allow larger notes."
        )


def check_note_size(path: Path | str, size: int) -> None:
    """Apply the same byte limit to reads and the final serialized file."""
    if size > settings.max_note_size_kb * 1024:
        raise NoteTooLargeError(path, (size + 1023) // 1024, settings.max_note_size_kb)


def read_note_bytes(path: Path) -> bytes:
    """Bound reads on the open file, even when it grows after the size check."""
    with path.open("rb") as f:
        check_note_size(path, os.fstat(f.fileno()).st_size)
        data = f.read(settings.max_note_size_kb * 1024 + 1)
    check_note_size(path, len(data))
    return data


def normalize_newlines(text: str) -> str:
    """Translate every line ending to a line feed."""
    return text.replace("\r\n", "\n").replace("\r", "\n")


def read_note_text(path: Path) -> str:
    """Read a bounded UTF-8 file with universal newline translation."""
    return normalize_newlines(read_note_bytes(path).decode("utf-8"))


def _fsync_directory(directory: Path) -> None:
    """Flush a directory's entries to disk, so a rename into it survives a crash."""
    try:
        fd = os.open(directory, os.O_RDONLY | getattr(os, "O_DIRECTORY", 0))
    except OSError as e:
        logger.debug(f"Cannot open {directory} to fsync it: {e}")
        return
    try:
        os.fsync(fd)
    except OSError as e:
        # Some filesystems refuse fsync on a directory; the rename itself is
        # still atomic there, only its durability is weaker.
        logger.debug(f"Cannot fsync directory {directory}: {e}")
    finally:
        os.close(fd)


def atomic_write(
    path: Path,
    content: str,
    encoding: str = "utf-8",
    *,
    sync_dir: bool = False,
    replace: bool = True,
    mode: int | None = None,
) -> None:
    """
    Atomically write content to a file using temp file + rename.

    This prevents data corruption from concurrent writes or crashes mid-write.
    The rename operation is atomic on POSIX systems, so a reader sees either
    the old file or the new one, never a partial write. The temp file is
    created in the target's directory and removed again if any step fails.

    Args:
        path: File to write
        content: Text to write
        encoding: Text encoding
        sync_dir: Also fsync the parent directory after the rename, so the
            new directory entry is durable and not only the file's data
        replace: If false, publish only if the destination does not exist
        mode: Permission bits, by default those of the file being replaced, or
            the umask's for a new file
    """
    if mode is None and replace:
        with suppress(FileNotFoundError):
            mode = S_IMODE(path.stat().st_mode)
    # Create temp file in same directory (ensures same filesystem for atomic rename)
    tmp_path = str(path.parent / f"{uuid4().hex}.tmp")
    fd = os.open(tmp_path, os.O_CREAT | os.O_EXCL | os.O_WRONLY, 0o666)
    try:
        with os.fdopen(fd, "w", encoding=encoding) as f:
            # Before any content, which a private file's text must not outrun.
            if mode is not None and S_IMODE(os.fstat(fd).st_mode) != mode:
                os.fchmod(fd, mode)
            f.write(content)
            f.flush()
            os.fsync(f.fileno())  # Ensure data is written to disk
        if replace:
            os.replace(tmp_path, path)
        else:
            # Unlike an existence check followed by rename, link cannot clobber
            # a file another writer created while we were writing the temp file.
            os.link(tmp_path, path)
            os.unlink(tmp_path)
    except Exception as e:
        # Log the actual error before cleanup and re-raise
        logger.warning(f"Atomic write failed for {path}: {e}")
        # Clean up temp file on error
        try:
            os.unlink(tmp_path)
        except OSError as cleanup_err:
            logger.debug(f"Failed to clean up temp file {tmp_path}: {cleanup_err}")
        raise
    if sync_dir:
        _fsync_directory(path.parent)


@contextmanager
def file_lock(path: Path, timeout: float = 10.0) -> Iterator[None]:
    """
    Acquire an exclusive file lock for safe read-modify-write operations.

    Uses POSIX flock() which is released automatically when the process exits
    or the file descriptor is closed.

    The lock file is created once and then left in place. ``flock`` is
    associated with the inode, not with the pathname, so unlinking the file
    does not release anybody's lock: a waiter that already opened it keeps its
    lock on the now unreachable inode, while the next arrival creates a fresh
    inode and takes an uncontended lock on that. Two holders, one note, and the
    read-modify-write this lock exists to serialise runs concurrently. Lock
    files are empty, and one accumulates per note UUID ever locked, including
    notes since deleted, so leaving them costs nothing worth that risk.

    An upgrade from a release that still unlinked is not made safe by keeping
    the same pathname; it only avoids guaranteeing separation. A process
    running the old code still unlinks the file out from under a new one.
    Restart every server process to leave the mixed-version window.

    Each acquisition opens its own descriptor, so a holder that enters the
    lock again for the same path blocks on itself until the timeout.

    Args:
        path: Path to file to lock
        timeout: Max seconds to wait for lock (raises TimeoutError if exceeded)

    Yields:
        None (lock is held while in context)
    """
    lock_path = path.with_suffix(path.suffix + ".lock")
    lock_path.parent.mkdir(parents=True, exist_ok=True)

    start = time.monotonic()
    fd = os.open(str(lock_path), os.O_CREAT | os.O_RDWR)
    try:
        while True:
            try:
                fcntl.flock(fd, fcntl.LOCK_EX | fcntl.LOCK_NB)
                break  # Lock acquired
            except BlockingIOError:
                if time.monotonic() - start > timeout:
                    raise TimeoutError(
                        f"Could not acquire lock on {path} within {timeout}s"
                    ) from None
                time.sleep(0.05)  # Brief sleep before retry
        try:
            yield
        finally:
            fcntl.flock(fd, fcntl.LOCK_UN)
    finally:
        os.close(fd)
