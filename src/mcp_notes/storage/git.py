"""Git versioning for notes."""

import logging
import os
import threading
from collections.abc import Iterator
from datetime import UTC, datetime
from itertools import islice
from pathlib import Path
from shutil import copyfile
from stat import S_ISREG
from tempfile import TemporaryDirectory
from typing import TypeGuard
from uuid import UUID

from git import GitCommandError, IndexFile, InvalidGitRepositoryError, Repo
from git.exc import BadName, CommandError
from git.objects import Blob, Commit

from mcp_notes.models import NoteVersion
from mcp_notes.settings import settings
from mcp_notes.storage.fileops import (
    NoteTooLargeError,
    atomic_write,
    check_note_size,
    file_lock,
    read_note_bytes,
)
from mcp_notes.storage.filesystem import NoteNotFoundError, NoteStore, PathTraversalError
from mcp_notes.storage.parser import parse_note, read_parsed_note
from mcp_notes.storage.slugify import extract_uuid_from_filename

logger = logging.getLogger(__name__)

# Lock directory, relative to the notes root. Named here because both the
# .gitignore written for a new repository and the per-checkout exclude added to
# an adopted one must agree on it.
LOCKS_EXCLUDE = ".locks/"


def _exclude_patterns(content: bytes) -> list[bytes]:
    """Split an exclude file into patterns the way git does.

    Git ends a pattern at a newline and strips at most one carriage return
    immediately before it. A lone carriage return is an ordinary character, so
    ``bytes.splitlines()`` is wrong here: it would treat one as a separator and
    find a rule git does not see.
    """
    return [line[:-1] if line.endswith(b"\r") else line for line in content.split(b"\n")]


class GitManager:
    """
    Git-based versioning for notes.

    Auto-commits on note creation, update, and deletion.
    Tracks notes by UUID across moves and renames.
    """

    def __init__(self, notes_dir: Path | None = None):
        """
        Initialize git manager.

        Args:
            notes_dir: Notes base directory (defaults to settings.dir)
        """
        self.base_dir = Path(notes_dir or settings.dir)
        self._repo: Repo | None = None
        self._repo_lock = threading.RLock()
        self._write_lock = self.base_dir / ".locks" / "git"

    def close(self) -> None:
        """Release GitPython resources without opening an unused repository."""
        with self._repo_lock:
            repo, self._repo = self._repo, None
            if repo is not None:
                repo.close()

    @property
    def repo(self) -> Repo | None:
        """Get or initialize git repository."""
        if not settings.git_enabled:
            return None

        if self._repo is not None:
            return self._repo

        with self._repo_lock, file_lock(self._write_lock):
            if self._repo is None:
                try:
                    repo = Repo(self.base_dir)
                    self._ensure_locks_excluded(repo)
                except InvalidGitRepositoryError:
                    repo = self._init_repo()
                self._repo = repo

        return self._repo

    def _ensure_locks_excluded(self, repo: Repo) -> None:
        """Keep the lock directory out of git for a repository we did not create.

        The `.gitignore` written by `_init_repo` covers repositories this class
        created, but a notes directory that was already a git repository never
        gets it. Per-note lock files are persistent runtime state, so without an
        exclusion they show up as untracked clutter and `git add -A` can commit
        them. Worse, a later checkout or a sync tool could then replace the
        inode of a lock somebody is holding, which is the failure the lock files
        are persistent to avoid in the first place.

        Writes to git's `info/exclude` rather than `.gitignore`: it is not
        itself version-controlled and never touches a file the user maintains.
        The path comes from `common_dir`, not `git_dir`, because git reads
        `info/exclude` from the common directory; a linked worktree's own
        `.git/worktrees/<name>/info/exclude` is not consulted, so the rule
        would have no effect there. That also means the rule is shared with
        every worktree of the repository.

        Idempotent, and best-effort: a bare repository has no working tree to
        exclude anything from, and failing to write the rule is not a reason to
        refuse to store notes. Read and written as bytes, since an adopted
        repository's exclude file need not be valid UTF-8 and mangling it would
        be worse than skipping the rule.
        """
        if repo.bare:
            return
        rule = LOCKS_EXCLUDE.encode()
        try:
            exclude_path = Path(repo.common_dir) / "info" / "exclude"
            prefix = b""
            if exclude_path.exists():
                existing = exclude_path.read_bytes()
                # Compared verbatim: leading whitespace is significant to git,
                # so " .locks/" is a different rule and must not satisfy this.
                # Split the way git does rather than with splitlines(), which
                # also breaks on a lone carriage return; git ends a pattern at a
                # newline and strips at most one carriage return before it, so
                # "scratch/\r.locks/" is one ineffective pattern to git and must
                # not read as an existing rule here.
                if rule in _exclude_patterns(existing):
                    return
                if existing and not existing.endswith(b"\n"):
                    prefix = b"\n"
            else:
                exclude_path.parent.mkdir(parents=True, exist_ok=True)
            with exclude_path.open("ab") as f:
                f.write(prefix + rule + b"\n")
            logger.debug(f"Excluded {LOCKS_EXCLUDE} in {exclude_path}")
        except OSError as e:
            logger.warning(f"Could not exclude {LOCKS_EXCLUDE} from git: {e}")

    def _init_repo(self) -> Repo:
        """Initialize a new git repository."""
        self.base_dir.mkdir(parents=True, exist_ok=True)

        with self._repo_lock:
            repo = Repo.init(self.base_dir)

            # Configure git user
            with repo.config_writer() as config:
                config.set_value("user", "name", settings.git_user_name)
                config.set_value("user", "email", settings.git_user_email)

            # Create .gitignore
            gitignore = self.base_dir / ".gitignore"
            gitignore_content = """.index/
.config/
.locks/
*.pyc
__pycache__/
.venv/
"""
            if not gitignore.exists():
                gitignore.write_text(gitignore_content)
            else:
                self._ensure_locks_excluded(repo)

            # Initial commit
            repo.index.add([".gitignore"])
            repo.index.commit("Initialize notes repository")

            logger.info(f"Initialized git repository at {self.base_dir}")
            return repo

    @staticmethod
    def _publish(repo: Repo, draft: IndexFile, head: Commit | None, message: str) -> str:
        """Prepare both the commit and the working index before advancing HEAD."""
        with TemporaryDirectory(dir=repo.git_dir) as tmp:
            # Hooks should see the proposed tree, never the user's staged changes.
            draft.write(Path(tmp) / "index", ignore_extension_data=True)
            commit = draft.commit(message, parent_commits=[head] if head else [], head=False)

        old = head.hexsha if head else Commit.NULL_HEX_SHA
        base = old if head else repo.git.hash_object("-t", "tree", os.devnull)
        index = Path(repo.index.path)
        lock = index.with_name(index.name + ".lock")
        lock.touch(exist_ok=False)
        try:
            # Snapshot only under Git's index lock. A native two-tree merge
            # preserves unrelated staging, rejects conflicts and updates TREE.
            if index.exists():
                copyfile(index, lock)
            else:
                repo.index.write(lock)
            repo.git.read_tree("-i", "-m", base, commit.hexsha, env={"GIT_INDEX_FILE": str(lock)})
            try:
                repo.git.update_ref("-m", message.splitlines()[0], "HEAD", commit.hexsha, old)
            except (CommandError, OSError):
                # An error reported after the ref changed is not a failed save.
                if not repo.head.is_valid() or repo.head.commit != commit:
                    raise
        except BaseException:
            lock.unlink(missing_ok=True)
            raise

        try:
            lock.replace(index)
        except OSError:
            # Roll back only our own ref update, while the original index is
            # still locked. Never undo the file if the commit remains published.
            try:
                repo.git.update_ref("HEAD", old, commit.hexsha)
            except (GitCommandError, OSError):
                logger.critical("Published %s but could not reconcile the Git index", commit.hexsha)
                return commit.hexsha
            finally:
                lock.unlink(missing_ok=True)
            raise
        return commit.hexsha

    def _commit(
        self,
        action: str,
        note_id: UUID,
        title: str,
        path: Path | None,
        *,
        old_path: Path | None = None,
        skip_unchanged: bool = False,
    ) -> str | None:
        """Commit only this note, never the user's unrelated staged changes.

        Build the tree from HEAD in memory. IndexFile.from_tree temporarily
        moves the real index aside, exposing it to concurrent native writers.
        """
        repo = self.repo
        if repo is None:
            return None
        path = path or self.base_dir / "notes" / f"{note_id}.md"
        with self._repo_lock, file_lock(self._write_lock):
            try:
                rel = str(path.relative_to(self.base_dir))
                head = repo.head.commit if repo.head.is_valid() else None
                if head is not None:
                    draft = IndexFile.new(repo, head.tree)
                else:
                    draft = repo.index
                    draft.entries = {}
                previous = None
                if head is not None and action != "create":
                    hint = str(old_path.relative_to(self.base_dir)) if old_path else rel
                    previous = self._find_note_path_in_tree(head, note_id, hint)
                if previous and (previous != rel or action == "delete"):
                    del draft.entries[previous, 0]
                if action != "delete":
                    old = draft.entries.get((rel, 0))
                    draft.add([rel], write=False)
                    if skip_unchanged and old and old.binsha == draft.entries[rel, 0].binsha:
                        return head.hexsha if head is not None else None
                elif not previous:
                    return None
                sha = self._publish(repo, draft, head, f"{action.capitalize()} note: {title}")
                logger.info(f"Git commit ({action}): {sha[:8]} - {title}")
                return sha
            except (CommandError, OSError, ValueError) as e:
                logger.error(f"Git commit ({action}) failed: {e}")
                return None

    def commit_create(self, note_id: UUID, title: str, path: Path | None = None) -> str | None:
        """Commit a newly created note."""
        return self._commit("create", note_id, title, path)

    def commit_update(self, note_id: UUID, title: str, path: Path | None = None) -> str | None:
        """Commit an update, accounting for a rename outside the store."""
        return self._commit("update", note_id, title, path)

    def checkpoint(self, note_id: UUID, title: str, path: Path) -> str | None:
        """Keep an imported or externally edited version before replacing it."""
        return self._commit("update", note_id, title, path, skip_unchanged=True)

    def commit_delete(self, note_id: UUID, title: str, path: Path | None = None) -> str | None:
        """Remove the path Git actually tracks, even if the hint predates a move."""
        return self._commit("delete", note_id, title, path)

    def commit_move(
        self,
        old_path: Path,
        new_path: Path,
        title: str,
    ) -> str | None:
        """Record a move already made by the store, or move a still-present source."""
        if self.repo is None:
            return None

        try:
            old_path.relative_to(self.base_dir)
            new_path.relative_to(self.base_dir)
        except ValueError as e:
            logger.error(f"Path not relative to base_dir: {e}")
            return None
        try:
            if not new_path.exists():
                os.link(old_path, new_path)
                old_path.unlink()
            note_id = extract_uuid_from_filename(new_path.name) or read_parsed_note(new_path).id
        except (OSError, ValueError, NoteTooLargeError) as e:
            logger.error(f"Git move failed: {e}")
            return None
        return self._commit("move", note_id, title, new_path, old_path=old_path)

    @staticmethod
    def _matches(blob: object, note_id: UUID) -> TypeGuard[Blob]:
        """Identify a note by its filename or, for hand-named files, its contents."""
        if not isinstance(blob, Blob) or not S_ISREG(blob.mode):
            return False
        path = str(blob.path)
        if not path.startswith("notes/") or not path.endswith(".md"):
            return False
        named = extract_uuid_from_filename(Path(path).name)
        if named is not None:
            return named == note_id
        try:
            check_note_size(path, blob.size)
            return parse_note(blob.data_stream.read().decode("utf-8")).id == note_id
        except (ValueError, NoteTooLargeError):
            return False

    @staticmethod
    def _find_note_path_in_tree(
        commit: Commit, note_id: UUID, hint: str | None = None
    ) -> str | None:
        """A path hint may be stale or have been reused by a different note."""
        if hint:
            try:
                if GitManager._matches(commit.tree / hint, note_id):
                    return hint
            except KeyError:
                pass
        for item in commit.tree.traverse():
            if GitManager._matches(item, note_id):
                return str(item.path)
        return None

    def _find_last_known_path(self, note_id: UUID) -> str | None:
        """Look in the last change or, for a deletion, its first parent."""
        repo = self.repo
        history = self.get_history(note_id, limit=1)
        if repo is None or not history:
            return None

        try:
            commit = repo.commit(history[0].commit_sha)
            path = self._find_note_path_in_tree(commit, note_id)
            if path is None and commit.parents:
                path = self._find_note_path_in_tree(commit.parents[0], note_id)
            return path
        except Exception as e:
            logger.warning(f"Failed to search history for note {note_id}: {e}")
            return None

    def get_history(
        self, note_id: UUID, limit: int = 10, path: Path | None = None
    ) -> list[NoteVersion]:
        """
        Get version history for a note.

        Follow the UUID even when an edit and move change most of the content.

        Args:
            note_id: Note UUID
            limit: Max versions to return
            path: Accepted for compatibility; history follows the UUID, not a path.

        Returns:
            List of NoteVersion objects, newest first
        """
        repo = self.repo
        if repo is None or limit <= 0:
            return []

        try:
            return list(islice(self._git_log_versions(repo, note_id), limit))
        except Exception as e:
            logger.warning(f"Failed to get history: {e}")
            return []

    @staticmethod
    def _git_log_versions(repo: Repo, note_id: UUID) -> Iterator[NoteVersion]:
        """Match both sides of each change, counting a move just once.

        A suffix-only pathspec loses earlier hand-named versions. Git's
        rename heuristic can also cross UUIDs when a filename is reused.
        Read raw changes in pages from a fixed revision, without guessing
        renames or scanning every note in every tree.
        """
        head = repo.head.commit.hexsha
        skip, size = 0, 128
        while True:
            log = repo.git.log(
                "--raw",
                "--no-abbrev",
                "--no-renames",
                "--diff-merges=first-parent",
                "--no-show-signature",
                "-z",
                "--format=%H%x00%ct%x00%s%x00%an",
                f"--skip={skip}",
                f"--max-count={size}",
                head,
                "--",
                "notes/*.md",
                kill_after_timeout=30,
            )
            fields = iter(log.split("\0"))
            count = 0
            sha = ""
            for record in fields:
                if not record:
                    continue
                if not record.lstrip("\n").startswith(":"):
                    sha = record
                    timestamp, message, author = next(fields), next(fields), next(fields)
                    count += 1
                    continue
                path = next(fields)
                if not sha:
                    continue
                before_mode, after_mode, before, after, _ = record.lstrip("\n:").split()
                if any(
                    GitManager._matches(Blob(repo, bytes.fromhex(oid), int(mode, 8), path), note_id)
                    for mode, oid in ((after_mode, after), (before_mode, before))
                    if mode != "000000"
                ):
                    yield NoteVersion(
                        commit_sha=sha,
                        timestamp=datetime.fromtimestamp(int(timestamp), tz=UTC),
                        message=message.strip(),
                        author=author,
                    )
                    sha = ""
            if count < size:
                return
            skip += count
            size *= 2

    def get_version_content(
        self,
        note_id: UUID,
        commit_sha: str,
        path: Path | None = None,
    ) -> str | None:
        """
        Get note content at a specific version.

        Args:
            note_id: Note UUID
            commit_sha: Git commit SHA
            path: Current path hint (will search tree if not exact match)

        Returns:
            Note content at that version, or None if not found
        """
        repo = self.repo
        if repo is None:
            return None

        try:
            commit = repo.commit(commit_sha)
            hint = None
            if path is not None and path.is_relative_to(self.base_dir):
                hint = str(path.relative_to(self.base_dir))
            note_path = self._find_note_path_in_tree(commit, note_id, hint)
            if note_path is None:
                return None
            blob = commit.tree / note_path
            check_note_size(note_path, blob.size)
            content: str = blob.data_stream.read().decode("utf-8")
            return content
        except (BadName, KeyError, GitCommandError, ValueError, NoteTooLargeError) as e:
            logger.warning(f"Failed to get version content: {e}")
            return None

    def is_note_deleted_at(self, note_id: UUID, commit_sha: str) -> bool:
        """Whether ``commit_sha`` is the commit that deleted this note.

        True when the commit resolves, the note's blob is absent from its tree,
        but is present in its first parent's tree. This is message-independent:
        it does not rely on the "Delete note: ..." commit subject, which a user
        could reproduce in an ordinary note title.

        Lets the tool layer tell "you asked to restore the deletion commit
        itself" (a clear user error) apart from a genuinely unknown version.

        Args:
            note_id: Note UUID
            commit_sha: Git commit SHA advertised by get_history

        Returns:
            True if the commit removed the note, False otherwise
        """
        repo = self.repo
        if repo is None:
            return False

        # GitPython resolves commits lazily, so a bad SHA only raises when the
        # tree/parents are first accessed: force that inside the try.
        try:
            commit = repo.commit(commit_sha)
            present_now = self._find_note_path_in_tree(commit, note_id) is not None
            parents = list(commit.parents)
        except (BadName, GitCommandError, ValueError) as e:
            logger.debug(f"Cannot resolve commit {commit_sha}: {e}")
            return False

        # Blob present in this commit -> it did not delete the note.
        if present_now:
            return False
        # Absent here but present in the first parent -> this commit removed it.
        if not parents:
            return False
        return self._find_note_path_in_tree(parents[0], note_id) is not None

    def restore_version(
        self,
        note_id: UUID,
        commit_sha: str,
        title: str,
        current_path: Path | None = None,
    ) -> str | None:
        """
        Restore a note to a previous version.

        Creates a new commit with the restored content.

        Args:
            note_id: Note UUID
            commit_sha: Commit to restore from
            title: Note title (for commit message)
            current_path: Current path to note file

        Returns:
            New commit SHA or None if failed
        """
        content = self.get_version_content(note_id, commit_sha, current_path)
        if content is None or self.repo is None:
            return None

        store = NoteStore(self.base_dir)
        try:
            with file_lock(store._get_note_lock_path(note_id)):
                # The caller's path can predate a move. Re-resolve under the
                # same UUID lock used by create, update and delete.
                try:
                    path = store._current_path(note_id)
                except NoteNotFoundError:
                    last_known = self._find_last_known_path(note_id)
                    if last_known is None:
                        return None
                    path = self.base_dir / last_known
                store._validate_path(path)
                return self._restore_file(store, path, note_id, title, commit_sha, content)
        except (OSError, ValueError, NoteTooLargeError, PathTraversalError) as e:
            logger.error(f"Cannot restore note {note_id}: {e}")
            return None

    def _restore_file(
        self, store: NoteStore, path: Path, note_id: UUID, title: str, commit_sha: str, content: str
    ) -> str | None:
        """Validate both versions before publishing, and undo a failed restore."""
        previous = None
        if path.exists():
            previous = read_note_bytes(path).decode("utf-8")
        # The original flat-file Git API also accepts files without YAML.
        legacy = path == store.notes_dir / f"{note_id}.md" and not (previous or "").startswith(
            "---"
        )
        for text in (previous, content):
            if text is not None and (not legacy or text.startswith("---")):
                if parse_note(text).id != note_id:
                    raise ValueError(f"Note ID mismatch in {path}")
        if previous is not None and not self.checkpoint(note_id, title, path):
            return None
        path.parent.mkdir(parents=True, exist_ok=True)
        store._validate_path(path)
        if previous is not None and read_note_bytes(path) != previous.encode("utf-8"):
            raise OSError(f"Note changed during restore: {path}")
        atomic_write(path, content, replace=previous is not None, sync_dir=True)
        message = f"{title}\n\nRestored from commit {commit_sha[:8]}"
        sha = None
        try:
            sha = self._commit("restore", note_id, message, path)
        finally:
            if not sha and read_note_bytes(path) == content.encode("utf-8"):
                if previous is None:
                    path.unlink()
                else:
                    atomic_write(path, previous, sync_dir=True)
        if sha:
            store.uuid_index.add(note_id, path)
        return sha
