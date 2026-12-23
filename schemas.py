from typing import Optional
from enum import Enum
import pydantic


class UserPromptStructure(pydantic.BaseModel):
    name: str
    title: Optional[str | None] = None
    description: Optional[str | None] = None
    tags: Optional[list[str] | None] = None
    meta: Optional[dict | None] = None

    prompt: str

class PromptsListStructure(pydantic.RootModel[dict[str, UserPromptStructure]]):
    pass

class EmbeddingsAndRerankersProvidersEnum(str, Enum):
    openai = 'openai'
    huggingface = 'huggingface'

class EmbeddingAndRerankerConfig(pydantic.BaseModel):
    provider: EmbeddingsAndRerankersProvidersEnum
    model: str
    api_key: Optional[str] = None
