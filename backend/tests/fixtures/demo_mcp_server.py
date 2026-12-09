"""A tiny stdio MCP server used by the test suite (and as a template for your own)."""

from mcp.server.mcpserver import MCPServer

server = MCPServer("demo")
_TODOS: list[str] = []


@server.tool()
def add_todo(item: str) -> str:
    """Add an item to the to-do list."""
    _TODOS.append(item)
    return f"Added '{item}'. {len(_TODOS)} items."


@server.tool()
def list_todos() -> list[str]:
    """List all to-do items."""
    return _TODOS


@server.tool()
def delete_all_todos() -> str:
    """Delete every to-do item."""
    _TODOS.clear()
    return "Deleted."


if __name__ == "__main__":
    server.run()  # stdio transport
