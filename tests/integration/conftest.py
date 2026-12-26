"""Integration test fixtures for mcp-notes."""

import pytest


@pytest.fixture
def integration_notes_dir(tmp_notes_dir):
    """Use the same isolated stores and collection ownership as the tool tests."""
    return tmp_notes_dir


@pytest.fixture
async def indexed_notes(integration_notes_dir):
    """Create and index several notes for search testing."""
    from mcp_notes.singletons import get_indexer
    from tests.tool_calls import create_note

    # Create notes with various content
    notes = []

    note1 = await create_note(
        title="Python Programming Guide",
        content=(
            "Python is a versatile programming language. It supports object-oriented, "
            "procedural, and functional paradigms."
        ),
        tags=["python", "programming"],
        category="tutorials/programming",
    )
    notes.append(note1)

    note2 = await create_note(
        title="JavaScript Basics",
        content=(
            "JavaScript is the language of the web. It runs in browsers and on servers "
            "with Node.js."
        ),
        tags=["javascript", "web"],
        category="tutorials/web",
    )
    notes.append(note2)

    note3 = await create_note(
        title="Database Design Patterns",
        content=(
            "Database normalization is crucial for data integrity. Learn about 1NF, 2NF, "
            "3NF and BCNF."
        ),
        tags=["database", "patterns"],
        category="tutorials/database",
    )
    notes.append(note3)

    note4 = await create_note(
        title="Python Web Frameworks",
        content=(
            "Flask and Django are popular Python web frameworks. FastAPI is gaining "
            "popularity for APIs."
        ),
        tags=["python", "web", "frameworks"],
        category="tutorials/programming",
    )
    notes.append(note4)

    note5 = await create_note(
        title="Meeting Notes: Q4 Planning",
        content=(
            "Discussed roadmap for Q4. Key priorities: improve search, add collaboration features."
        ),
        tags=["meetings", "planning"],
        category="work/meetings",
    )
    notes.append(note5)

    # Force index all notes
    indexer = await get_indexer()
    await indexer.index_all(force=True)

    # Verify GlobalVocabulary is properly registered
    # (ensures tests won't fail due to vocabulary issues)
    doc_count = indexer.global_vocab.get_codebase_doc_count(indexer.codebase_id)
    if doc_count == 0:
        raise RuntimeError(
            f"GlobalVocabulary not registered for '{indexer.codebase_id}' after indexing. "
            f"Expected > 0 docs, got {doc_count}"
        )

    return notes
