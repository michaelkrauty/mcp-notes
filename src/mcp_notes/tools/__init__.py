"""MCP adapters over the shared operations. Importing a module registers its tools."""

# Import order is the order in which clients see the tools.
# ruff: noqa: I001

from mcp_notes.tools import search
from mcp_notes.tools import notes
from mcp_notes.tools import organize
from mcp_notes.tools import glossary
from mcp_notes.tools import facts
from mcp_notes.tools import health

__all__ = ["search", "notes", "organize", "glossary", "facts", "health"]
