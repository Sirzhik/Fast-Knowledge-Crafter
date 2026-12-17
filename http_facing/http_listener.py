from fastapi import APIRouter


router = APIRouter(prefix="/rest", tags=["rest"])

@router.get("/ping")
async def read_root():
    return {"Ping!": "Pong!"}
