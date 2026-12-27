import pydantic


class RecordCreate(pydantic.BaseModel):
    text: str
    vector: list[float]
    metadata: dict = pydantic.Field(default_factory=dict)

class Record(RecordCreate):
    id: int

class RecordMatch(Record):
    distance: float
