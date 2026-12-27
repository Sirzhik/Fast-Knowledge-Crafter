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

class ChunkerConfig(pydantic.BaseModel):
    chunk_size: int = pydantic.Field(gt=0)
    chunk_overlap: int = pydantic.Field(ge=0)

    @pydantic.model_validator(mode='after')
    def validate_overlap(self):
        if self.chunk_overlap >= self.chunk_size:
            raise ValueError('chunk_overlap must be smaller than chunk_size')
        return self

class DatabaseConfig(pydantic.BaseModel):
    model_config = pydantic.ConfigDict(hide_input_in_errors=True)

    host: str = 'localhost'
    port: int = 5432
    dbname: str
    username: str
    password: Optional[pydantic.SecretStr] = None
    table_name: str = pydantic.Field('rag_records', pattern=r'^[A-Za-z_][A-Za-z0-9_]{0,62}$')
    vector_dim: int = pydantic.Field(1024, gt=0)
