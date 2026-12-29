import pydantic


class RecordCreate(pydantic.BaseModel):
    text: str
    vector: list[float]
    metadata: dict = pydantic.Field(default_factory=dict)

class Record(RecordCreate):
    id: int

class RecordMatch(Record):
    distance: float


class RecordResponse(pydantic.BaseModel):
    id: int
    text: str
    metadata: dict


class RecordMatchResponse(RecordResponse):
    distance: float
