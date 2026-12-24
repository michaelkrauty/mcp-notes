from __future__ import annotations

import json
import sys
from pathlib import Path
from unittest.mock import AsyncMock
from uuid import uuid4

import pytest
from mcp import Client
from mcp.client.stdio import StdioServerParameters, stdio_client
from mcp.server import MCPServer
from mcp.types import TextContent
from pydantic import ValidationError
from vector_core import UNSET

from mcp_notes import __version__
from mcp_notes.facts import (
    FactSource,
    FactStore,
    SourceIntegrityManager,
    SourceStatus,
    SourceType,
)
from mcp_notes.ops import facts
from mcp_notes.server import EXPECTED_TOOLS, mcp
from mcp_notes.settings import settings
from mcp_notes.storage.filesystem import NoteStore
from mcp_notes.tools.facts import FactInput

ROOT = Path(__file__).resolve().parents[1]


async def assert_safe_tool_dispatch(client: Client) -> None:
    result = await client.call_tool("read_note", {"note_id": "not-a-uuid"})

    assert result.is_error
    expected = {"error": {"code": "invalid_uuid", "message": "Invalid UUID: not-a-uuid"}}
    assert result.structured_content == expected
    assert isinstance(result.content[0], TextContent)
    assert json.loads(result.content[0].text) == expected


def test_server_uses_public_sdk_v2_metadata() -> None:
    assert isinstance(mcp, MCPServer)
    assert mcp.name == "mcp-notes"
    assert mcp.version == __version__


@pytest.mark.asyncio
async def test_server_supports_modern_and_legacy_protocols(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    monkeypatch.setattr(settings, "auto_index", False)

    async with Client(mcp, cache=None) as modern:
        assert modern.protocol_version == "2026-07-28"
        assert modern.server_info is not None
        assert modern.server_info.name == "mcp-notes"
        assert modern.server_info.version == __version__
        assert "Search before creating" in modern.instructions
        assert modern.server_capabilities.resources is not None

        first = await modern.list_tools()
        second = await modern.list_tools()
        tool_names = [tool.name for tool in first.tools]

        assert tool_names == [tool.name for tool in second.tools] == EXPECTED_TOOLS
        assert first.result_type == "complete"
        assert first.ttl_ms == 0
        assert first.cache_scope == "private"
        assert first.meta == {
            "io.modelcontextprotocol/serverInfo": {
                "name": "mcp-notes",
                "version": __version__,
            }
        }

        assert len(tool_names) == 18
        assert (await modern.list_resources()).resources == []
        assert (await modern.list_resource_templates()).resource_templates == []
        await assert_safe_tool_dispatch(modern)

    async with Client(mcp, mode="legacy", cache=None) as legacy:
        assert legacy.protocol_version == "2025-11-25"
        assert legacy.server_info is not None
        assert legacy.server_info.name == "mcp-notes"
        assert legacy.server_info.version == __version__
        assert [tool.name for tool in (await legacy.list_tools()).tools] == EXPECTED_TOOLS
        await assert_safe_tool_dispatch(legacy)


@pytest.mark.asyncio
async def test_glossary_update_distinguishes_omitted_from_null(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    update = AsyncMock(return_value={"id": "entry"})
    monkeypatch.setattr(settings, "auto_index", False)
    monkeypatch.setattr("mcp_notes.ops.glossary.update_glossary_entry", update)

    async with Client(mcp, cache=None) as client:
        arguments = {"action": "update", "term_or_id": "API"}
        await client.call_tool("manage_glossary", {**arguments, "definition": "New"})
        assert update.await_args.kwargs["domain"] is UNSET
        assert update.await_args.kwargs["aliases"] is UNSET
        await client.call_tool("manage_glossary", {**arguments, "domain": None, "aliases": None})
        assert update.await_args.kwargs["domain"] is None
        assert update.await_args.kwargs["aliases"] is None
        result = await client.call_tool("manage_glossary", {"action": "rename"})
        assert result.is_error


READ_ONLY = {
    *("search_notes", "list_notes", "read_note", "list_organization", "query_glossary"),
    *("query_facts", "verify_facts", "get_status"),
}
# These overwrite or delete something. The others only add, or derive data again.
DESTRUCTIVE = {
    *("update_note", "delete_note", "organize_notes", "manage_glossary", "edit_fact"),
    "delete_fact",
}


def test_every_tool_declares_what_it_does() -> None:
    tools = {tool.name: tool.annotations for tool in mcp._tool_manager.list_tools()}
    assert {name for name, hints in tools.items() if hints.read_only_hint} == READ_ONLY
    assert {name for name, hints in tools.items() if hints.destructive_hint} == DESTRUCTIVE
    for name, hints in tools.items():
        assert hints.open_world_hint is False
        if name not in READ_ONLY:
            assert hints.read_only_hint is False and hints.destructive_hint is not None


def titles(schema: object) -> list[object]:
    """Every title annotation in a schema, but not the parameters of that name."""
    if isinstance(schema, list):
        return [title for item in schema for title in titles(item)]
    if not isinstance(schema, dict):
        return []
    nested = [
        list(value.values()) if key in ("properties", "$defs") else value
        for key, value in schema.items()
    ]
    return [schema["title"]] if "title" in schema else titles(nested)


def test_schemas_are_typed_and_have_no_generated_titles() -> None:
    schemas = {tool.name: tool.parameters for tool in mcp._tool_manager.list_tools()}
    assert titles(schemas) == []
    assert all(schema["additionalProperties"] is False for schema in schemas.values())
    for name in ("create_note", "update_note"):
        assert "title" in schemas[name]["properties"]
    assert "title" in schemas["create_note"]["required"]

    def choices(tool: str, name: str) -> list[str]:
        schema = schemas[tool]["properties"][name]
        return next(s["enum"] for s in schema.get("anyOf", [schema]) if "enum" in s)

    assert choices("list_notes", "sort_by") == ["modified", "created", "title"]
    assert choices("list_organization", "kind") == ["tags", "categories"]
    assert choices("organize_notes", "kind") == ["tag", "category"]
    assert schemas["organize_notes"]["properties"]["dry_run"]["default"] is True
    assert choices("verify_facts", "status") == ["deleted", "modified", "all"]
    sources = ["note", "document", "glossary", "manual"]
    assert choices("revalidate_sources", "source_type") == sources
    assert schemas["add_facts"]["properties"]["facts"]["minItems"] == 1
    # Fully declared, although the operation checks the rows
    fact = schemas["add_facts"]["properties"]["facts"]["items"]
    assert fact["properties"].keys() == facts._FACT_FIELDS
    assert fact["required"] == ["subject", "predicate", "object"]
    assert fact["additionalProperties"] is False
    assert fact["properties"]["source_type"]["anyOf"][0]["enum"] == sources
    # Part of the hash that finds duplicates, so the default must match the store's.
    assert fact["properties"]["subject_type"]["default"] == "entity"
    assert fact["properties"]["object_type"]["default"] == "entity"


@pytest.mark.asyncio
async def test_failures_are_errors_and_lists_have_an_envelope(
    monkeypatch: pytest.MonkeyPatch, tmp_path: Path
) -> None:
    monkeypatch.setattr(settings, "auto_index", False)
    store = NoteStore(tmp_path)
    note = store.create("Title", "Body")
    monkeypatch.setattr("mcp_notes.tools.search.get_store", lambda: store)
    down = AsyncMock(side_effect=ConnectionRefusedError("nothing there"))
    monkeypatch.setattr("mcp_notes.tools.search.get_search", down)

    async def error(name: str, arguments: dict) -> dict:
        result = await client.call_tool(name, arguments)
        assert result.is_error
        assert len(result.content) == 1
        return result.structured_content["error"]

    async with Client(mcp, cache=None) as client:
        for arguments in ({"after": "2024-02-30"}, {"query": "a before:2024-13-01"}):
            assert (await error("search_notes", arguments))["code"] == "invalid_input"
        # What a tool raises has the same form.
        assert await error("search_notes", {"query": "text"}) == {
            "code": "service_unavailable",
            "message": "nothing there",
        }
        result = await client.call_tool("list_notes", {})
        assert not result.is_error
        (content,) = result.content
        listed = json.loads(content.text)
        assert (listed["truncated"], listed["notes"]) == (False, [])
        assert [(n["id"], n["path"]) for n in listed["results"]] == [(str(note.id), str(note.path))]
        # The schema rejects these before the tool runs. They have the same form too.
        for name, arguments, message in (
            ("list_notes", {"sort_by": "size"}, "sort_by: Input should be 'modified', 'created'"),
            ("search_notes", {"query": "a", "limit": 0}, "limit: Input should be greater than"),
            ("read_note", {}, "note_id: Field required"),
            ("add_facts", {"facts": []}, "facts: List should have at least 1 item"),
            # A boolean is no number, although Python takes true for 1.
            ("edit_fact", {"fact_id": "a", "confidence": True}, "confidence: Input should be a"),
            ("query_facts", {"min_confidence": False}, "min_confidence: Input should be a valid"),
        ):
            reported = await error(name, arguments)
            assert reported["code"] == "invalid_input"
            assert reported["message"].startswith(message)
        assert (await client.call_tool("no_such_tool", {})).is_error


@pytest.mark.asyncio
async def test_rows_of_a_batch_are_checked_one_by_one(
    monkeypatch: pytest.MonkeyPatch, tmp_path: Path, mock_collection_mutation: AsyncMock
) -> None:
    """A row that is wrong leaves the others alone, also if it does not fit the schema."""
    monkeypatch.setattr(settings, "auto_index", False)
    store = FactStore(db_path=tmp_path / "facts.db")
    monkeypatch.setattr("mcp_notes.tools.facts.get_fact_store", lambda: store)
    monkeypatch.setattr("mcp_notes.tools.facts.get_fact_indexer", AsyncMock())
    fact = {"subject": "Project", "predicate": "uses", "object": "Library"}
    wrong = [
        (fact | {"confidence": True}, "confidence must be a number between 0.0 and 1.0, got True"),
        (fact | {"confidence": 2}, "confidence must be between 0.0 and 1.0, got 2"),
        ({"subject": "Project", "predicate": "uses"}, "Missing required field(s): object"),
        (fact | {"object": 1}, "object must be a string"),
        (fact | {"objects": "a"}, "Unknown field(s): objects"),
        (fact | {"valid_from": "2024-02-30"}, "Invalid valid_from date format: 2024-02-30"),
        ("Project uses Library", "A fact must be an object"),
    ]
    rows = [fact, *(row for row, _ in wrong), fact, fact | {"object": "Other", "confidence": 1}]
    with pytest.raises(ValidationError, match="confidence"):
        FactInput(**wrong[0][0])

    async with Client(mcp, cache=None) as client:
        result = await client.call_tool("add_facts", {"facts": rows})
        assert not result.is_error
        report = json.loads(result.content[0].text)
        assert (report["added"], report["duplicates"]) == (2, 1)
        assert [(row["index"], row["status"]) for row in report["results"]] == [
            (0, "added"),
            (len(wrong) + 1, "duplicate"),
            (len(wrong) + 2, "added"),
        ]
        assert [row["index"] for row in report["errors"]] == list(range(1, len(wrong) + 1))
        for error, (_, reason) in zip(report["errors"], wrong, strict=True):
            assert error["error"].startswith(reason)

        # Nothing was stored, so this is a failure, with the reason for every row.
        result = await client.call_tool("add_facts", {"facts": rows[1:3]})
        assert result.is_error
        error = result.structured_content["error"]
        assert error["code"] == "invalid_input" and "row 1: confidence must" in error["message"]

    assert {fact.object_value for fact in store.query()} == {"Library", "Other"}
    store.close()


@pytest.mark.asyncio
@pytest.mark.parametrize("unknown", [{"factId": "x"}, {"dry_run": True}])
async def test_unknown_arguments_stop_a_call(
    monkeypatch: pytest.MonkeyPatch, tmp_path: Path, unknown: dict
) -> None:
    """Without them, this one would mark the note sources of every fact as current."""
    monkeypatch.setattr(settings, "auto_index", False)
    store = FactStore(db_path=tmp_path / "facts.db")
    note_id = uuid4()
    source = FactSource(source_type=SourceType.NOTE, source_id=note_id)
    fact = store.create("Project", "uses", "Library", source=source)
    integrity = SourceIntegrityManager(store)
    integrity.mark_note_modified(note_id)
    monkeypatch.setattr("mcp_notes.tools.facts.get_fact_store", lambda: store)
    monkeypatch.setattr("mcp_notes.tools.facts.get_integrity_manager", lambda: integrity)

    async with Client(mcp, cache=None) as client:
        result = await client.call_tool("revalidate_sources", {"source_type": "note", **unknown})
        assert result.is_error
        (name,) = unknown
        assert result.structured_content == {
            "error": {
                "code": "invalid_input",
                "message": f"Unknown arguments: {name}. "
                "revalidate_sources takes fact_id, source_id, source_type",
            }
        }
        # Nor does a blank one widen the call.
        for blank in ({"source_id": "", "source_type": "note"}, {"fact_id": " "}):
            result = await client.call_tool("revalidate_sources", blank)
            assert result.is_error
            assert result.structured_content["error"]["code"] == "invalid_input"
        for tool in EXPECTED_TOOLS:
            result = await client.call_tool(tool, unknown | {"no_such_argument": 1})
            assert result.structured_content["error"]["code"] == "invalid_input"
            assert "no_such_argument" in result.structured_content["error"]["message"]

    assert store.read(fact.id).sources[0].status == SourceStatus.MODIFIED
    store.close()


@pytest.mark.asyncio
@pytest.mark.parametrize(
    ("mode", "expected_protocol"),
    [("auto", "2026-07-28"), ("legacy", "2025-11-25")],
)
async def test_stdio_entrypoint_supports_modern_and_legacy_wire_protocols(
    mode: str,
    expected_protocol: str,
) -> None:
    params = StdioServerParameters(
        command=str(Path(sys.executable).with_name("mcp-notes")),
        cwd=ROOT,
        env={"NOTES_AUTO_INDEX": "false", "VECTOR_EMBEDDING_CONFIG": ""},
    )

    async with Client(stdio_client(params), mode=mode, cache=None) as client:
        assert client.protocol_version == expected_protocol
        assert client.server_info is not None
        assert client.server_info.name == "mcp-notes"
        assert client.server_info.version == __version__
        assert [tool.name for tool in (await client.list_tools()).tools] == EXPECTED_TOOLS
        await assert_safe_tool_dispatch(client)
