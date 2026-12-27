import logging
from pathlib import Path

from langchain_core.embeddings import Embeddings
from pdfreader import SimplePDFViewer
from pdfreader.viewer.pdfviewer import PageDoesNotExist

from rag import Chunker, Embedding, RAGDBController
from rag.schemas import RecordCreate
from schemas import EmbeddingAndRerankerConfig

logger = logging.getLogger(__name__)


def list_pdf_files(directory: str | Path = './docs') -> list[str]:
    path = Path(directory)
    if not path.is_dir():
        raise NotADirectoryError(f'PDF directory does not exist or is not a directory: {path}')
    files = []
    for file in path.iterdir():
        if file.is_file() and file.suffix.lower() == '.pdf':
            files.append(str(file.resolve()))
    return sorted(files)


def extract_pdf_text(path: str | Path) -> str:
    pages = []
    with open(path, 'rb') as file:
        viewer = SimplePDFViewer(file)
        while True:
            try:
                viewer.render()
                pages.append(''.join(viewer.canvas.strings))
                viewer.next()
            except PageDoesNotExist:
                break
    text = '\n'.join(pages)
    if not text.strip():
        raise ValueError(f'No text could be extracted from PDF: {path}')
    return text


class RAGWriter:
    def __init__(
        self,
        *,
        db: RAGDBController,
        chunker: Chunker,
        embeddings: EmbeddingAndRerankerConfig,
        scrapper_name: str,
    ) -> None:
        self.db = db
        self.chunker = chunker
        self.embeddings = embeddings
        self.scrapper_name = scrapper_name
        self.embedder: Embeddings | None = None

    async def write(self, files: list[str], *, rewrite: bool) -> None:
        existing = await self.db.get_scrapper_sources(self.scrapper_name)
        for path in files:
            if path in existing and not rewrite:
                logger.info('Skipping existing PDF: %s', path)
                continue
            chunks = self._create_chunks(path)
            vectors = self._create_vectors(chunks)
            records = self._create_records(path, chunks, vectors)
            await self.db.replace_scrapper_document(self.scrapper_name, path, records)
            logger.info('Saved PDF: %s (%d chunks)', path, len(records))

    def _create_chunks(self, path: str) -> list[str]:
        text = extract_pdf_text(path)
        chunks = self.chunker(text)
        if not chunks:
            raise ValueError(f'No chunks could be created from PDF: {path}')
        return chunks

    def _create_vectors(self, chunks: list[str]) -> list[list[float]]:
        if self.embedder is None:
            self.embedder = Embedding(self.embeddings)()
        vectors = self.embedder.embed_documents(chunks)
        if len(vectors) != len(chunks):
            raise ValueError(
                f'Embedder returned {len(vectors)} vectors for {len(chunks)} chunks'
            )
        return vectors

    def _create_records(
        self, path: str, chunks: list[str], vectors: list[list[float]]
    ) -> list[RecordCreate]:
        records = []
        for chunk, vector in zip(chunks, vectors, strict=True):
            records.append(RecordCreate(
                text=chunk,
                vector=vector,
                metadata={'source': path, 'scrapper': self.scrapper_name},
            ))
        return records
