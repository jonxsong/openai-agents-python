from __future__ import annotations

import sys
from pathlib import Path

import pytest

from agents import UserError
from agents.mcp import MCPServerStdio
from agents.mcp._compat import MCP_V2, result_is_error, tool_input_schema

LEGACY_SERVER_PATH = Path(__file__).parent / "servers" / "legacy.py"


@pytest.mark.asyncio
async def test_stdio_connects_to_legacy_server():
    server = MCPServerStdio(
        name="legacy-test-server",
        params={"command": sys.executable, "args": [str(LEGACY_SERVER_PATH)]},
    )

    async with server:
        tools = await server.list_tools()
        result = await server.call_tool("legacy_tool", {})
        protocol_version = getattr(server.session, "protocol_version", None)

    assert [tool.name for tool in tools] == ["legacy_tool"]
    assert result.content[0].type == "text"
    assert result_is_error(result) is False
    if MCP_V2:
        assert protocol_version == "2025-06-18"
        assert server.server_initialize_result is not None


@pytest.mark.asyncio
async def test_uncached_tool_validation_uses_the_current_connection(tmp_path: Path) -> None:
    required_arg = tmp_path / "required-arg.txt"
    required_arg.write_text("legacy", encoding="utf-8")
    server = MCPServerStdio(
        name="reconnect-test-server",
        params={"command": sys.executable, "args": [str(LEGACY_SERVER_PATH), str(required_arg)]},
        cache_tools_list=False,
    )

    async with server:
        old_tools = await server.list_tools()
        assert tool_input_schema(old_tools[0])["required"] == ["legacy"]
        with pytest.raises(UserError, match="missing required parameters: legacy"):
            await server.call_tool("legacy_tool", {"current": "hello"})

    required_arg.write_text("current", encoding="utf-8")
    async with server:
        assert server.cached_tools == old_tools
        result = await server.call_tool("legacy_tool", {"current": "hello"})
        reply = result.content[0]
        assert reply.type == "text"
        assert reply.text == "current"
        new_tools = await server.list_tools()
        assert tool_input_schema(new_tools[0])["required"] == ["current"]
        assert server.cached_tools == new_tools
        with pytest.raises(UserError, match="missing required parameters: current"):
            await server.call_tool("legacy_tool", {"legacy": "hello"})
