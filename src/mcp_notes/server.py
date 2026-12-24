"""MCP Notes Server - Semantic note management with vector search."""

import logging

from vector_core.mcp import strip_tool_schema_titles, verify_tools_registered

# Importing the tools registers them with mcp.
from mcp_notes import tools  # noqa: F401
from mcp_notes.app import mcp
from mcp_notes.settings import settings
from mcp_notes.singletons import get_indexer

logger = logging.getLogger(__name__)

# Expected tools for verification (catches silent import failures)
EXPECTED_TOOLS = [
    "search_notes",
    "list_notes",
    "read_note",
    "create_note",
    "update_note",
    "delete_note",
    "list_organization",
    "organize_notes",
    "query_glossary",
    "manage_glossary",
    "query_facts",
    "add_facts",
    "edit_fact",
    "delete_fact",
    "verify_facts",
    "revalidate_sources",
    "get_status",
    "index_notes",
]

strip_tool_schema_titles(mcp)
for tool in mcp._tool_manager.list_tools():
    # NotesServer rejects other arguments
    tool.parameters["additionalProperties"] = False


async def startup() -> None:
    """Run startup tasks."""
    # Auto-index on startup if enabled
    if settings.auto_index:
        logger.info("Auto-indexing notes on startup...")
        try:
            indexer = await get_indexer()
            status = await indexer.index_all()
            logger.info(f"Indexed {status.indexed_notes}/{status.total_notes} notes")
        except Exception as e:
            logger.warning(f"Auto-index failed: {e}")


def main() -> None:
    """Run the stdio server."""
    logging.basicConfig(
        level=logging.INFO,
        format="%(asctime)s - %(name)s - %(levelname)s - %(message)s",
    )

    logger.info("Starting mcp-notes server")
    logger.info(f"Notes directory: {settings.dir}")
    logger.info(f"Git enabled: {settings.git_enabled}")
    logger.info(f"Auto-index: {settings.auto_index}")

    # Verify all expected tools are registered (catches silent import failures)
    verify_tools_registered(mcp, EXPECTED_TOOLS, "mcp-notes")

    # The MCPServer lifespan runs startup and cleanup on the serving event loop.
    mcp.run()
