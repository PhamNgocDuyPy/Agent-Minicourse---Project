"""FastMCP server exposing KeyCraft read-only order and inventory APIs over stdio."""

from pathlib import Path
from typing import Any

from fastmcp import FastMCP

from src.config import DOCS_DIR
from src.tools import check_inventory as _check_inventory
from src.tools import get_order_status as _get_order_status

mcp = FastMCP("keycraft-helpdesk-api")


@mcp.tool
def get_order_status(order_id: str) -> dict[str, Any]:
    """Get the delivery status of one KeyCraft order (e.g. KC1024). Read-only."""
    return _get_order_status(order_id)


@mcp.tool
def check_inventory(keyword: str) -> dict[str, Any]:
    """Search KeyCraft product inventory and prices by product name or SKU. Read-only."""
    return _check_inventory(keyword)


@mcp.resource("keycraft://policies/return")
def return_policy_resource() -> str:
    """Expose the KeyCraft return & refund policy document as an MCP resource."""
    policy_path = Path(DOCS_DIR) / "return_refund_policy.md"
    return policy_path.read_text(encoding="utf-8")


if __name__ == "__main__":
    mcp.run(show_banner=False)
