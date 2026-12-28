from schemas import EmbeddingAndRerankerConfig, EmbeddingsAndRerankersProvidersEnum


class Reranker:
    def __init__(self, config: EmbeddingAndRerankerConfig):
        self.config = config

    def use_huggingface_reranker(self):
        from sentence_transformers import CrossEncoder

        return CrossEncoder(self.config.model)

    def use_openai_reranker(self):
        raise ValueError('OpenAI reranking is not supported')

    def __call__(self):
        match self.config.provider:
            case EmbeddingsAndRerankersProvidersEnum.openai:
                return self.use_openai_reranker()
            case EmbeddingsAndRerankersProvidersEnum.huggingface:
                return self.use_huggingface_reranker()
            case _:
                raise ValueError(f'Unsupported provider: {self.config.provider}')
