from schemas import EmbeddingAndRerankerConfig, EmbeddingsAndRerankersProvidersEnum


class Embedding:
    def __init__(self, config: EmbeddingAndRerankerConfig):
        self.config = config # EMBEDDINGS

    def use_huggingface_embeddings(self):
        from langchain_huggingface import HuggingFaceEmbeddings
        return HuggingFaceEmbeddings(model=self.config.model)

    def use_openai_embeddings(self):
        from langchain_openai import OpenAIEmbeddings
        return OpenAIEmbeddings(model=self.config.model)

    def __call__(self):
        match self.config.provider:
            case EmbeddingsAndRerankersProvidersEnum.openai:
                return self.use_openai_embeddings()
            case EmbeddingsAndRerankersProvidersEnum.huggingface:
                return self.use_huggingface_embeddings()
            case _:
                raise ValueError(f"Unsupported provider: {self.config.provider}")
