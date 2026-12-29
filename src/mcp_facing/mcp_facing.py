import fastmcp
from fastmcp.exceptions import ToolError
from fastmcp.prompts import Prompt
from schemas import UserPromptStructure, PromptsListStructure
from parse_config import DATABASE, EMBEDDINGS, RERANKER
from rag import Embedding, RAGDBController, Reranker
from rag.schemas import RecordMatchResponse, RecordResponse


mcp = fastmcp.FastMCP()

@mcp.tool
async def ping():
    """Ping-pong"""
    return "pong"


@mcp.tool
async def rag_search(
    query: str, embedding_count: int = 20, final_count: int = 5
) -> list[RecordMatchResponse]:
    if DATABASE is None:
        raise RuntimeError('Database configuration is not available')

    embedder = Embedding(EMBEDDINGS)()
    reranker = Reranker(RERANKER)()
    async with RAGDBController(DATABASE) as db:
        matches = await db.search_and_rerank(
            query=query,
            embedder=embedder,
            reranker=reranker,
            embedding_count=embedding_count,
            final_count=final_count,
        )
    return [RecordMatchResponse.model_validate(match, from_attributes=True) for match in matches]


@mcp.tool
async def get_record(record_id: int) -> RecordResponse:
    if DATABASE is None:
        raise RuntimeError('Database configuration is not available')

    async with RAGDBController(DATABASE) as db:
        record = await db.get_record(record_id)
    if record is None:
        raise ToolError(f'Record {record_id} not found')
    return RecordResponse.model_validate(record, from_attributes=True)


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
