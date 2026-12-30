"""Query filter parsing for notes search."""

import re
from dataclasses import dataclass, field
from datetime import UTC, datetime
from typing import TYPE_CHECKING

from mcp_notes.constants import normalize_tag
from mcp_notes.storage.slugify import slugify_category_path

if TYPE_CHECKING:
    from vector_core.storage.models import Condition


@dataclass
class SearchFilters:
    """Parsed search filters from query string."""

    # Semantic query (after removing filters)
    query: str = ""

    # Tag filters
    tags: list[str] = field(default_factory=list)
    exclude_tags: list[str] = field(default_factory=list)

    # Category filter
    category: str | None = None

    # Date filters
    after: datetime | None = None
    before: datetime | None = None
    invalid_dates: list[str] = field(default_factory=list)  # Such as "after:2024-02-30"

    # Title filter
    title_contains: str | None = None

    def narrow_dates(self, after: datetime | None = None, before: datetime | None = None) -> None:
        """Intersect additional bounds with every date already supplied."""
        if after is not None:
            self.after = max(after, self.after or after)
        if before is not None:
            self.before = min(before, self.before or before)

    def add_tags(self, tags: list[str] | None) -> None:
        """Add explicit tag filters, normalized to stored form and de-duplicated.

        Mirrors how ``tag:`` query syntax is parsed, so a caller passing
        ``["Work"]`` filters on the stored ``"work"`` instead of matching
        nothing. ``None`` and tags that normalize to empty are ignored.
        """
        for raw in tags or []:
            tag = normalize_tag(raw)
            if tag and tag not in self.tags:
                self.tags.append(tag)

    def set_category(self, category: str | None) -> None:
        """Set the category filter, normalized to its stored slug form.

        Categories are slugified before being written to disk (and into the
        index payload), so a filter must run through the same transform or a
        caller passing ``"Work & Projects"`` / ``"Finance"`` would never match
        the stored ``"work-projects"`` / ``"finance"`` and silently return
        nothing. ``None`` or a value that normalizes to empty clears it.
        """
        if not category:
            self.category = None
            return
        self.category = slugify_category_path(category) or None


# Filters start a word. A substring of an identifier or URL is search text.
# A date ends at the next space, so that a wrong one is reported instead of searched for.
FILTER_PATTERN = re.compile(
    r'(?<!\S)(?:(-?tag|category|title):(?:"([^"]+)"|(\S+))|(after|before):(\S*))'
)


def parse_search_query(query: str) -> SearchFilters:
    """
    Parse search query into semantic query and filters.

    Supported syntax:
    - tag:tagname - Filter by tag
    - -tag:tagname - Exclude tag
    - category:path - Filter by category
    - after:YYYY-MM-DD - Created after date
    - before:YYYY-MM-DD - Created before date
    - title:text - Title contains text

    Quotes hold a value with spaces together: title:"release plan"

    Example:
        "meeting notes about auth tag:work after:2024-01-01"
        -> query="meeting notes about auth", tags=["work"], after=2024-01-01

    Args:
        query: Raw search query

    Returns:
        SearchFilters with parsed values
    """
    filters = SearchFilters()

    for match in FILTER_PATTERN.finditer(query):
        name, quoted, word, bound, day = match.groups()
        value = quoted or word
        if bound:
            # A note has to match all dates
            try:
                date = datetime.strptime(day, "%Y-%m-%d").replace(tzinfo=UTC)
            except ValueError:
                filters.invalid_dates.append(match.group(0))
                continue
            filters.narrow_dates(**{bound: date})
        elif name == "tag":
            filters.add_tags([value])
        elif name == "-tag":
            tag = normalize_tag(value)
            if tag and tag not in filters.exclude_tags:
                filters.exclude_tags.append(tag)
        elif name == "category":
            if filters.category is None:
                filters.set_category(value)
        elif filters.title_contains is None:
            filters.title_contains = value.strip()

    # Clean up remaining query
    filters.query = " ".join(FILTER_PATTERN.sub("", query).split())

    return filters


def filters_to_qdrant(filters: SearchFilters) -> "list[Condition]":
    """
    Convert SearchFilters to Qdrant filter conditions.

    The title filter is missing, because Qdrant only matches parts of a text
    in the same case. The category matches exactly, because Qdrant matches no
    prefix. The search engine selects the child categories itself.

    Args:
        filters: Parsed search filters

    Returns:
        List of Qdrant conditions, all of which a point must meet
    """
    from vector_core.storage.models import (  # noqa: PLC0415
        DatetimeRange,
        FieldCondition,
        Filter,
        MatchAny,
        MatchValue,
    )

    conditions: list[Condition] = []

    # Tag filters (must have all specified tags). Skip empty tags defensively:
    # a MatchValue("") matches no stored tag and would filter out every result.
    for tag in filters.tags:
        if not tag:
            continue
        conditions.append(FieldCondition(key="tags", match=MatchValue(value=tag)))

    if filters.exclude_tags:
        excluded = FieldCondition(key="tags", match=MatchAny(any=filters.exclude_tags))
        conditions.append(Filter(must_not=[excluded]))

    if filters.category:
        conditions.append(FieldCondition(key="category", match=MatchValue(value=filters.category)))

    if filters.after or filters.before:
        created = DatetimeRange(gte=filters.after, lt=filters.before)
        conditions.append(FieldCondition(key="created", range=created))

    return conditions
