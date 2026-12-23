"""CLI and MCP server for semantic note management."""

__version__ = "1.5.1"


def main() -> None:
    """Run the MCP server."""
    from mcp_notes.__main__ import main as _main  # noqa: PLC0415

    _main()


__all__ = ["main", "__version__"]
