"""MCP stdio client adapter for calling KeyCraft order & inventory tools via FastMCP."""

import asyncio
import json
import sys
from typing import Any

from fastmcp import Client
from fastmcp.client.transports import StdioTransport

from src.config import ROOT_DIR


async def _call_mcp_tool_async(tool_name: str, args: dict[str, Any]) -> dict[str, Any]:
    transport = StdioTransport(
        command=sys.executable,
        args=["-m", "src.mcp_server"],
        cwd=str(ROOT_DIR),
    )
    async with Client(transport) as client:
        result = await client.call_tool(tool_name, args)
        if getattr(result, "data", None) is not None and isinstance(result.data, dict):
            return result.data
        if getattr(result, "structured_content", None) and isinstance(
            result.structured_content, dict
        ):
            return result.structured_content
        if getattr(result, "content", None):
            text = result.content[0].text
            return json.loads(text)
        return {
            "ok": False,
            "error": "MCP server returned empty response.",
            "hint": "Retry.",
        }


async def _list_mcp_tools_async() -> list[str]:
    transport = StdioTransport(
        command=sys.executable,
        args=["-m", "src.mcp_server"],
        cwd=str(ROOT_DIR),
    )
    async with Client(transport) as client:
        tools = await client.list_tools()
        return [t.name for t in tools]


def call_mcp_tool(tool_name: str, args: dict[str, Any]) -> dict[str, Any]:
    """Synchronously execute a tool exposed by src.mcp_server over stdio."""
    return asyncio.run(_call_mcp_tool_async(tool_name, args))


def list_mcp_tools() -> list[str]:
    """Discover tool names exposed by src.mcp_server over stdio."""
    return asyncio.run(_list_mcp_tools_async())
