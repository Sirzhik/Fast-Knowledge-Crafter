from abc import ABC, abstractmethod

from rag import Chunker


class BaseScrapper(ABC):
    def __init__(self, *, chunk_size: int, chunk_overlap: int) -> None:
        self.chunker = Chunker(chunk_size=chunk_size, chunk_overlap=chunk_overlap)

    @staticmethod
    @abstractmethod
    def parameter() -> list[str] | None:
        pass

    @abstractmethod
    async def run(self) -> None:
        pass
