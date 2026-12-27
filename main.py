import sys
import asyncio

import uvicorn
from fastapi import FastAPI

from http_facing import tools_router, prompt_router, register_endpoints
from mcp_facing import mcp, register_prompts
from parse_config import *

logger = logging.getLogger(__name__)
logging.basicConfig(level=logging.INFO)
mcp_app = mcp.http_app(path="/")
app = FastAPI(lifespan=mcp_app.lifespan)

def main():
    if USE_HTTP:
        if PROMPTS:
            register_endpoints(PROMPTS)

        app.include_router(prompt_router)
        app.include_router(tools_router)
    if USE_MCP:
        if PROMPTS:
            register_prompts(PROMPTS)
        app.mount('/mcp', mcp_app)


if __name__ == '__main__':
    if len(sys.argv) > 1 and sys.argv[1] == 'serve':
        main()
        uvicorn.run(app, host=HOST, port=PORT)
    elif len(sys.argv) > 1 and sys.argv[1] == 'cli':
        if len(sys.argv) < 3:
            raise SystemExit('Usage: uv run --all-packages main.py cli <scrapper> [arguments]')
        from scrappers import get_scrapper

        try:
            scrapper_module = get_scrapper(sys.argv[2])
        except ValueError as exc:
            raise SystemExit(str(exc)) from exc
        scrapper = scrapper_module.create_scrapper(sys.argv[3:])
        asyncio.run(scrapper.run())
    else:
        logger.info('Help temp action')
