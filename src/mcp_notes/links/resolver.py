"""Link resolution for [[uuid]] syntax."""

import logging
from collections.abc import Iterable, Iterator
from uuid import UUID

from mcp_notes.models import BrokenLink, NoteLinks, NoteSummary
from mcp_notes.storage.filesystem import (
    NoteNotFoundError,
    NoteStore,
    NoteTooLargeError,
    PathTraversalError,
    summarize,
)
from mcp_notes.storage.parser import extract_inline_links, parse_note

logger = logging.getLogger(__name__)


class LinkResolver:
    """
    Resolves and tracks [[uuid]] links between notes.

    Provides:
    - Forward links (outgoing): Notes this note links to
    - Backlinks (incoming): Notes that link to this note
    - Broken link detection
    """

    def __init__(self, note_store: NoteStore | None = None):
        """
        Initialize link resolver.

        Args:
            note_store: NoteStore instance
        """
        self.note_store = note_store or NoteStore()

    def get_note_links(self, note_id: UUID) -> NoteLinks:
        """
        Get all links for a note.

        Args:
            note_id: Note UUID

        Returns:
            NoteLinks with outgoing, incoming (backlinks), and broken links
        """
        try:
            note = self.note_store.read(note_id)
            parsed = parse_note(note.content)
        except (
            NoteNotFoundError,
            ValueError,
            PathTraversalError,
            NoteTooLargeError,
            OSError,
        ):
            # The source note is missing, or present-but-corrupt (unparseable
            # frontmatter), oversized, or unreadable. It has no resolvable links,
            # so return an empty result instead of crashing the whole links view,
            # mirroring the per-file tolerance of NoteStore.iter_all/list_all.
            return NoteLinks()

        # Get outgoing links (from frontmatter + inline)
        outgoing_ids = set(parsed.links)
        inline_links = extract_inline_links(parsed.body)
        outgoing_ids.update(inline_links)

        # Resolve outgoing links
        outgoing = []
        broken = []
        for target_id in outgoing_ids:
            try:
                summary = self.note_store.get_summary(target_id)
                outgoing.append(summary)
            except (
                NoteNotFoundError,
                ValueError,
                PathTraversalError,
                NoteTooLargeError,
                OSError,
            ):
                # The target is missing, or present-but-corrupt (unparseable
                # frontmatter), oversized, or unreadable. In every case it is not
                # a usable link, so report it as broken rather than letting one
                # bad note abort the entire links view.
                logger.debug("Treating link target %s as broken", target_id)
                broken.append(target_id)

        # Find incoming links (backlinks)
        incoming = self._find_backlinks(note_id)

        return NoteLinks(
            outgoing=outgoing,
            incoming=incoming,
            broken=broken,
        )

    def _find_backlinks(self, note_id: UUID) -> list[NoteSummary]:
        """Find all notes that link to this note.

        Uses already-parsed data to avoid N+1 query pattern - we don't
        re-read files we've already parsed during iteration.
        """
        backlinks = []

        for parsed, category in self.note_store.iter_all():
            if parsed.id == note_id:
                continue

            # Check frontmatter links first
            if note_id in parsed.links:
                # Use already-parsed data instead of re-reading file
                backlinks.append(summarize(parsed, category))
                continue

            # Check inline links
            inline = extract_inline_links(parsed.body)
            if note_id in inline:
                # Use already-parsed data instead of re-reading file
                backlinks.append(summarize(parsed, category))

        return backlinks

    def _outgoing(self) -> Iterator[tuple[NoteSummary, set[UUID]]]:
        for parsed, category in self.note_store.iter_all():
            targets = set(parsed.links)
            targets.update(extract_inline_links(parsed.body))
            yield summarize(parsed, category), targets

    def _broken(self, notes: Iterable[tuple[NoteSummary, set[UUID]]]) -> list[BrokenLink]:
        return [
            BrokenLink(
                source_note_id=note.id, source_note_title=note.title, broken_target_id=target
            )
            for note, targets in notes
            for target in targets
            if not self.note_store.exists(target)
        ]

    @staticmethod
    def _orphans(notes: list[tuple[NoteSummary, set[UUID]]]) -> list[NoteSummary]:
        # As with backlinks, a reference to oneself is not an incoming link.
        linked = {target for note, targets in notes for target in targets if target != note.id}
        return [note for note, _ in notes if note.id not in linked]

    def get_all_broken_links(self) -> list[BrokenLink]:
        """Find all broken links across all notes."""
        return self._broken(self._outgoing())

    def get_orphan_notes(self) -> list[NoteSummary]:
        """Find notes with no incoming links."""
        return self._orphans(list(self._outgoing()))

    def link_health(self) -> tuple[int, list[BrokenLink], list[NoteSummary]]:
        """Scan once, finishing UUID discovery before testing whether targets exist."""
        notes = list(self._outgoing())
        return len(notes), self._broken(notes), self._orphans(notes)
