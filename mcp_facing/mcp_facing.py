import fastmcp


mcp = fastmcp.FastMCP()

@mcp.tool
async def ping():
    """Ping-pong"""
    return "pong"
