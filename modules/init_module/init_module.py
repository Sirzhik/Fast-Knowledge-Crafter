import argparse
import logging

from modules import BaseModule
from rag import Embedding, Reranker
from schemas import EmbeddingAndRerankerConfig, EmbeddingsAndRerankersProvidersEnum


logger = logging.getLogger(__name__)


class InitModule(BaseModule):
    def __init__(
        self,
        *,
        embeddings: EmbeddingAndRerankerConfig,
        reranker: EmbeddingAndRerankerConfig,
        chunk_size: int,
        chunk_overlap: int,
    ) -> None:
        super().__init__(chunk_size=chunk_size, chunk_overlap=chunk_overlap)
        self.embeddings = embeddings
        self.reranker = reranker

    @staticmethod
    def parameter() -> list[str]:
        return []

    async def run(self) -> None:
        if self.embeddings.provider == EmbeddingsAndRerankersProvidersEnum.huggingface:
            logger.info('Initializing embedding model: %s', self.embeddings.model)
            Embedding(self.embeddings)()
        elif self.embeddings.provider == EmbeddingsAndRerankersProvidersEnum.openai:
            logger.info('OpenAI embedding models are remote; no local download is needed')
        else:
            raise ValueError(f'Unsupported embedding provider: {self.embeddings.provider}')

        logger.info('Initializing reranker model: %s', self.reranker.model)
        Reranker(self.reranker)()
        logger.info('Model initialization complete')


def create_module(arguments: list[str]) -> InitModule:
    parser = argparse.ArgumentParser(
        prog='uv run --all-packages main.py cli init',
        description='Download configured local models into the model cache.',
    )
    parser.parse_args(arguments)

    from parse_config import CHUNKER, EMBEDDINGS, RERANKER

    return InitModule(
        embeddings=EMBEDDINGS,
        reranker=RERANKER,
        chunk_size=CHUNKER.chunk_size,
        chunk_overlap=CHUNKER.chunk_overlap,
    )
