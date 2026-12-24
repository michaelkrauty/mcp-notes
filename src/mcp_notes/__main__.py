"""Entry point of the mcp-notes stdio server."""

import argparse

from mcp_notes import __version__


def main() -> None:
    """Answer --help and --version, or run the server."""
    parser = argparse.ArgumentParser(
        prog="mcp-notes",
        description="Start the notes MCP server on stdio. For the CLI, run 'notes --help'.",
        allow_abbrev=False,
    )
    parser.add_argument("--version", action="version", version=f"mcp-notes {__version__}")
    parser.parse_args()
    # The server loads every backend, so it waits until the arguments are known.
    from mcp_notes.server import main as run  # noqa: PLC0415

    run()


if __name__ == "__main__":
    main()
