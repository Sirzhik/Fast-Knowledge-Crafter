from pydantic import BaseModel, Field


class PromptInput(BaseModel):
    prompt_query: str


class RAGSearchInput(BaseModel):
    query: str
    embedding_count: int = Field(default=20, gt=0)
    final_count: int = Field(default=5, gt=0)
