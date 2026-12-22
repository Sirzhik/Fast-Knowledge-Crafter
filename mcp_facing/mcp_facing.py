import fastmcp
from fastmcp.prompts import Prompt
from parse_config import UserPromptStructure, PromptsListStructure


mcp = fastmcp.FastMCP()

@mcp.tool
async def ping():
    """Ping-pong"""
    return "pong"

def create_prompt(prompt_template: UserPromptStructure) -> Prompt:
    async def prompt_fn(query: str) -> str:
        return prompt_template.prompt.replace("{query}", query)

    return Prompt.from_function(
        fn=prompt_fn,
        name=prompt_template.name,
        title=prompt_template.title,
        description=prompt_template.description,
        tags=set(prompt_template.tags) if prompt_template.tags else None,
        meta=prompt_template.meta,
    )


def register_prompts(prompts: PromptsListStructure) -> None:
    for _, prompt_cfg in prompts.root.items():
        mcp.add_prompt(create_prompt(prompt_cfg))
