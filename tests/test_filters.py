"""Tests for search filters (query parsing and filtering)."""

from datetime import UTC, datetime

import pytest
from qdrant_client import QdrantClient, models
from vector_core.storage.models import Filter, encode

from mcp_notes.search.filters import SearchFilters, filters_to_qdrant, parse_search_query


class TestParseSearchQuery:
    """Tests for parse_search_query function."""

    def test_plain_query(self):
        """Plain query without filters."""
        result = parse_search_query("meeting notes about authentication")

        assert result.query == "meeting notes about authentication"
        assert result.tags == []
        assert result.category is None
        assert result.after is None
        assert result.before is None

    def test_filter_names_inside_words_are_text(self):
        text = "etag:value subtitle:plan subcategory:work project-tag:old path/before:today"
        assert parse_search_query(text) == SearchFilters(query=text)

    def test_single_tag(self):
        """Query with single tag filter."""
        result = parse_search_query("meeting notes tag:work")

        assert result.query == "meeting notes"
        assert result.tags == ["work"]

    def test_multiple_tags(self):
        """Query with multiple tag filters."""
        result = parse_search_query("notes tag:python tag:testing")

        assert result.query == "notes"
        assert "python" in result.tags
        assert "testing" in result.tags

    def test_exclude_tag(self):
        """Query with excluded tag."""
        result = parse_search_query("-tag:personal notes")

        assert result.exclude_tags == ["personal"]
        assert result.tags == []
        assert result.query == "notes"

    def test_mixed_include_exclude_tags(self):
        """Query with both include and exclude tags."""
        result = parse_search_query("-tag:draft notes tag:work")

        assert "work" in result.tags
        assert "draft" in result.exclude_tags
        assert "notes" in result.query

    def test_category_filter(self):
        """Query with category filter."""
        result = parse_search_query("notes category:projects/mcp")

        assert result.query == "notes"
        assert result.category == "projects/mcp"

    def test_category_filter_normalized_to_slug(self):
        """A non-slug category is normalized to its stored slug form, so a
        ``category:Work`` filter matches the stored ``work`` instead of
        silently matching nothing (sibling of tag normalization)."""
        assert parse_search_query("notes category:Work").category == "work"
        assert parse_search_query("notes category:Work/ProjectX").category == "work/projectx"

    def test_after_date(self):
        """Query with after date filter."""
        result = parse_search_query("notes after:2024-01-15")

        assert result.query == "notes"
        assert result.after is not None
        assert result.after.year == 2024
        assert result.after.month == 1
        assert result.after.day == 15
        assert result.after.tzinfo == UTC

    def test_before_date(self):
        """Query with before date filter."""
        result = parse_search_query("notes before:2024-06-30")

        assert result.query == "notes"
        assert result.before is not None
        assert result.before.year == 2024
        assert result.before.month == 6
        assert result.before.day == 30

    def test_date_range(self):
        """Query with both after and before dates."""
        result = parse_search_query("notes after:2024-01-01 before:2024-12-31")

        assert result.after is not None
        assert result.before is not None
        assert result.after < result.before

    def test_title_filter(self):
        """Query with title filter."""
        result = parse_search_query("notes title:meeting")

        assert result.query == "notes"
        assert result.title_contains == "meeting"

    @pytest.mark.parametrize("position", ["{} notes", "notes {}", "more {} notes"])
    def test_quoted_values(self, position):
        """Quotes hold a value together, even one that looks like a filter."""
        found = parse_search_query(position.format('title:"Release tag:x plan"'))
        assert (found.title_contains, found.tags) == ("Release tag:x plan", [])
        assert "Release" not in found.query and '"' not in found.query
        assert parse_search_query(position.format('tag:"My Tag"')).tags == ["my-tag"]
        assert parse_search_query(position.format('-tag:"My Tag"')).exclude_tags == ["my-tag"]
        found = parse_search_query(position.format('category:"My Work/Sub"'))
        assert found.category == "my-work/sub"

    def test_all_filters_combined(self):
        """Query with multiple different filters."""
        query = "search term tag:work category:projects after:2024-01-01 title:auth"

        result = parse_search_query(query)

        assert result.query == "search term"
        assert "work" in result.tags
        assert result.category == "projects"
        assert result.after is not None
        assert result.title_contains == "auth"

    def test_tags_normalized_lowercase(self):
        """Tags are normalized to lowercase."""
        result = parse_search_query("notes tag:UPPERCASE tag:MixedCase")

        assert "uppercase" in result.tags
        assert "mixedcase" in result.tags

    def test_duplicate_tags_deduplicated(self):
        """Duplicate tags are deduplicated."""
        result = parse_search_query("notes tag:work tag:work tag:work")

        assert result.tags.count("work") == 1

    def test_invalid_uuid_ignored(self):
        """Invalid UUID in link filter is left in query (links_to not a supported filter)."""
        result = parse_search_query("notes links_to:not-a-uuid")

        # links_to is not a recognized filter, so it stays in the query text
        assert "links_to:not-a-uuid" in result.query

    def test_extra_whitespace_cleaned(self):
        """Extra whitespace in query is cleaned."""
        result = parse_search_query("  search   term   tag:work  ")

        assert result.query == "search term"

    def test_empty_query(self):
        """Empty query produces empty result."""
        result = parse_search_query("")

        assert result.query == ""
        assert result.tags == []

    def test_only_filters_no_query(self):
        """Query with only filters produces empty query string."""
        result = parse_search_query("tag:work category:projects")

        assert result.query == ""
        assert "work" in result.tags
        assert result.category == "projects"


class TestFiltersToQdrant:
    """Tests for filters_to_qdrant function."""

    def test_tag_filter(self):
        """Tag filter produces Qdrant condition."""
        filters = SearchFilters(tags=["work"])

        conditions = filters_to_qdrant(filters)

        assert len(conditions) == 1
        assert conditions[0].key == "tags"

    def test_multiple_tags(self):
        """Multiple tags produce multiple conditions."""
        filters = SearchFilters(tags=["work", "important"])

        conditions = filters_to_qdrant(filters)

        assert len(conditions) == 2

    def test_category_filter(self):
        """Category filter matches exactly; the search engine adds the child categories."""
        (condition,) = filters_to_qdrant(parse_search_query("category:projects/mcp"))
        assert (condition.key, condition.match.value) == ("category", "projects/mcp")

    def test_empty_filters(self):
        """Empty filters produce no conditions."""
        filters = SearchFilters()

        conditions = filters_to_qdrant(filters)

        assert conditions == []

    @pytest.mark.parametrize(
        ("filters", "selected"),
        [
            (SearchFilters(after=datetime(2024, 6, 1, tzinfo=UTC)), {"june", "july"}),
            (SearchFilters(before=datetime(2024, 6, 1, tzinfo=UTC)), {"january"}),
            (
                SearchFilters(
                    after=datetime(2024, 1, 1, tzinfo=UTC), before=datetime(2024, 7, 1, tzinfo=UTC)
                ),
                {"january", "june"},
            ),
            (SearchFilters(exclude_tags=["draft", "old"]), {"june", "undated"}),
            (SearchFilters(tags=["work"], exclude_tags=["draft"]), {"june"}),
        ],
    )
    def test_dates_and_excluded_tags(self, filters, selected):
        """The day in "after" belongs to the range, the one in "before" does not."""
        client = QdrantClient(location=":memory:")
        size = models.VectorParams(size=1, distance=models.Distance.DOT)
        client.create_collection("notes", vectors_config=size)
        payloads = [
            {"title": "january", "created": "2024-01-01T00:00:00+00:00", "tags": ["old"]},
            {"title": "june", "created": "2024-06-01T00:00:00Z", "tags": ["work"]},
            {"title": "july", "created": "2024-06-30T23:00:00-05:00", "tags": ["work", "draft"]},
            {"title": "undated"},
        ]
        points = [
            models.PointStruct(id=number, vector=[1.0], payload=payload)
            for number, payload in enumerate(payloads)
        ]
        client.upsert("notes", points)

        found, _ = client.scroll(
            "notes",
            models.Filter.model_validate_json(encode(Filter(must=filters_to_qdrant(filters)))),
        )

        assert {point.payload["title"] for point in found} == selected


class TestParseSearchQueryInvalidValues:
    """Tests for invalid filter values in parse_search_query."""

    @pytest.mark.parametrize(
        "text",
        [
            "after:2024-99-99",
            "before:2024-13-45",
            "after:2024-02-30",
            "after:2024",
            "before:20240105",
            "after:not-a-date",
            "after:2024-01-01junk",
            "before:2024-01-01,",
            "before:",
        ],
    )
    def test_invalid_date_is_reported(self, text):
        """What is not a date up to the next space is neither a filter nor searched for."""
        result = parse_search_query(f"notes {text}")

        assert result.invalid_dates == [text]
        assert (result.after, result.before) == (None, None)
        assert result.query == "notes"

    def test_every_date_is_checked(self):
        """A valid date does not hide an invalid one that follows."""
        result = parse_search_query("notes after:2024-01-01 after:2024-02-30 before:soon")

        assert result.invalid_dates == ["after:2024-02-30", "before:soon"]
        assert result.query == "notes"

    def test_repeated_dates_narrow_the_range(self):
        """A note has to match every filter."""
        result = parse_search_query(
            "after:2024-01-01 before:2024-09-01 after:2024-03-01 before:2024-06-01"
        )

        assert result.after == datetime(2024, 3, 1, tzinfo=UTC)
        assert result.before == datetime(2024, 6, 1, tzinfo=UTC)

    def test_date_filter_is_a_word_of_its_own(self):
        """The end of another word is text."""
        result = parse_search_query("hereafter:2024-01-01")

        assert (result.query, result.after) == ("hereafter:2024-01-01", None)

    def test_date_needs_no_leading_zeros(self):
        """A day or month with one digit is a date like any other."""
        result = parse_search_query("notes after:2024-1-5 before:2024-02-9")

        assert result.after == datetime(2024, 1, 5, tzinfo=UTC)
        assert result.before == datetime(2024, 2, 9, tzinfo=UTC)
        assert result.invalid_dates == []

    def test_valid_and_invalid_date_mixed(self):
        """Valid filters work even with invalid ones present."""
        result = parse_search_query("notes after:2024-99-01 before:2024-06-15")

        assert result.after is None
        assert result.invalid_dates == ["after:2024-99-01"]
        assert result.before is not None
        assert result.before.day == 15
