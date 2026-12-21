from typing import Coroutine, Any, Callable

from fastapi import APIRouter
from http_facing.schemas import PromptInput
from parse_config import UserPromptStructure, PromptsListStructure

tools_router = APIRouter(prefix="/tools", tags=["rest"])
prompt_router = APIRouter(prefix="/prompt", tags=["rest"])


@tools_router.get("/ping")
async def read_root():
    return {"Ping!": "Pong!"}


def create_endpoint(prompt_template: UserPromptStructure) -> Callable[..., Coroutine[Any, Any, dict[str, str]]]:
    async def endpoint(data: PromptInput) -> dict[str, str]:
        result = prompt_template.prompt.replace(
            "{query}",
            data.prompt_query
        )

        return {"prompt": result}

    return endpoint


def register_endpoints(prompts: PromptsListStructure) -> None:
    for name, prompt in prompts.root.items():
        prompt_router.add_api_route(
            path=f"/{name}",
            endpoint=create_endpoint(prompt),
            methods=["POST"],
            name=f"prompt_{name}"
        )
