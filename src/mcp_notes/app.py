"""MCPServer application instance for mcp-notes.

This module creates the shared MCPServer instance that all tool modules import.
Separating this avoids circular imports when modularizing tools.
"""

import asyncio
from collections.abc import AsyncIterator
from contextlib import asynccontextmanager
from typing import Any

import anyio
from mcp.server import MCPServer
from mcp.server.mcpserver import Context
from mcp.server.mcpserver.exceptions import ToolError
from mcp.types import CallToolResult, InputRequiredResult
from pydantic import ValidationError
from vector_core.errors import ErrorCode
from vector_core.mcp import mcp_error_result

from mcp_notes import __version__


@asynccontextmanager
async def lifespan(_: MCPServer[None]) -> AsyncIterator[None]:
    """Run startup in the background and clean up on the server's event loop."""
    # Lazy imports avoid the app -> singletons/tools -> app registration cycle.
    from mcp_notes.server import startup  # noqa: PLC0415
    from mcp_notes.singletons import cleanup_async_resources  # noqa: PLC0415

    # Indexing can wait on the embedding backend, so it must not delay the handshake.
    startup_task = asyncio.create_task(startup())
    try:
        yield None
    finally:
        with anyio.CancelScope(shield=True):
            startup_task.cancel()
            await asyncio.gather(startup_task, return_exceptions=True)
            await cleanup_async_resources()


class NotesServer(MCPServer[None]):
    """Rejects arguments that do not fit a tool's schema in the form of the tools' own errors."""

    async def call_tool(
        self, name: str, arguments: dict[str, Any], context: Context[None, Any] | None = None
    ) -> CallToolResult | InputRequiredResult:
        """Call a tool, whose decorators only see calls with valid arguments."""
        if tool := self._tool_manager.get_tool(name):
            # The SDK would drop unknown arguments, and with them what was to limit the call.
            known = tool.parameters["properties"]
            if unknown := sorted(arguments.keys() - known.keys()):
                return mcp_error_result(
                    ErrorCode.INVALID_INPUT,
                    f"Unknown arguments: {', '.join(unknown)}. "
                    f"{name} takes {', '.join(known) or 'none'}",
                )
        try:
            return await super().call_tool(name, arguments, context)
        except ToolError as e:
            if not isinstance(e.__cause__, ValidationError):
                raise
            problems = [
                f"{'.'.join(map(str, problem['loc']))}: {problem['msg']}"
                for problem in e.__cause__.errors()
            ]
            return mcp_error_result(ErrorCode.INVALID_INPUT, "; ".join(problems))


INSTRUCTIONS = """\
Markdown notes with semantic search, a glossary, and facts as subject-predicate-object triples.
Search before creating a note, term or fact. Link notes with [[uuid]].
Notes are files at the "path" that results give. After changing one directly, call index_notes.
Lists come as {"results", "truncated", "notes"}. If truncated, narrow the filters or raise limit.
"""

# Initialize the MCP server shared across all tool modules.
mcp = NotesServer("mcp-notes", version=__version__, instructions=INSTRUCTIONS, lifespan=lifespan)
