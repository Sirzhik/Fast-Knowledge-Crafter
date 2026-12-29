from typing import Coroutine, Any, Callable

from fastapi import APIRouter, HTTPException
from http_facing.schemas import PromptInput, RAGSearchInput
from schemas import UserPromptStructure, PromptsListStructure
from parse_config import DATABASE, EMBEDDINGS, RERANKER
from rag import Embedding, RAGDBController, Reranker
from rag.schemas import RecordMatchResponse, RecordResponse

tools_router = APIRouter(prefix="/tools", tags=["rest"])
prompt_router = APIRouter(prefix="/prompt", tags=["rest"])


@tools_router.get("/ping")
async def read_root():
    return {"Ping!": "Pong!"}


@tools_router.post("/rag-search")
async def rag_search(data: RAGSearchInput) -> list[RecordMatchResponse]:
    if DATABASE is None:
        raise RuntimeError('Database configuration is not available')

    embedder = Embedding(EMBEDDINGS)()
    reranker = Reranker(RERANKER)()
    async with RAGDBController(DATABASE) as db:
        matches = await db.search_and_rerank(
            query=data.query,
            embedder=embedder,
            reranker=reranker,
            embedding_count=data.embedding_count,
            final_count=data.final_count,
        )
    return [RecordMatchResponse.model_validate(match, from_attributes=True) for match in matches]


@tools_router.get("/rag-record/{record_id}")
async def get_record(record_id: int) -> RecordResponse:
    if DATABASE is None:
        raise RuntimeError('Database configuration is not available')

    async with RAGDBController(DATABASE) as db:
        record = await db.get_record(record_id)
    if record is None:
        raise HTTPException(status_code=404, detail=f'Record {record_id} not found')
    return RecordResponse.model_validate(record, from_attributes=True)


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
