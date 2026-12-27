from langchain_text_splitters import RecursiveCharacterTextSplitter


class Chunker:
    def __init__(self, chunk_size: int, chunk_overlap: int) -> None:
        self.chunk_size = chunk_size
        self.chunk_overlap = chunk_overlap
        self.text_splitter = (RecursiveCharacterTextSplitter.
                              from_tiktoken_encoder(encoding_name='cl100k_base',
                                                    chunk_size=self.chunk_size,
                                                    chunk_overlap=self.chunk_overlap))

    def __call__(self, text: str) -> list[str]:
        return self.text_splitter.split_text(text)
