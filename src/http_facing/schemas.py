from pydantic import BaseModel

class PromptInput(BaseModel):
    prompt_query: str
