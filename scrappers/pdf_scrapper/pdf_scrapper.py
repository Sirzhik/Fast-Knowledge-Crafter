import logging
from pathlib import Path

from rag import RAGDBController
from schemas import DatabaseConfig, EmbeddingAndRerankerConfig
from scrappers import BaseScrapper

from .arguments import create_parser, parameter
from .rag_writer import RAGWriter, list_pdf_files


logger = logging.getLogger(__name__)
SCRAPPER_NAME = 'pdf'


class PDFScrapper(BaseScrapper):
    @staticmethod
    def parameter() -> list[str]:
        return parameter()

    def __init__(
        self,
        *,
        database: DatabaseConfig,
        embeddings: EmbeddingAndRerankerConfig,
        chunk_size: int,
        chunk_overlap: int,
        directory: str | Path = './docs',
        rewrite: bool = False,
        clear: bool = False,
        delete: bool = False,
    ) -> None:
        if sum((rewrite, clear, delete)) > 1:
            raise ValueError('-rw, -cl and -d cannot be used together')
        super().__init__(chunk_size=chunk_size, chunk_overlap=chunk_overlap)
        self.database = database
        self.embeddings = embeddings
        self.directory = directory
        self.rewrite = rewrite
        self.clear = clear
        self.delete = delete

    async def run(self) -> None:
        files = [] if self.delete else list_pdf_files(self.directory)
        async with RAGDBController(self.database) as db:
            await db.init_table()
            if self.delete:
                count = await db.delete_scrapper_records(SCRAPPER_NAME)
                logger.info('Removed %d records for PDF scrapper', count)
                return
            if self.clear:
                count = await db.clear_missing_scrapper_documents(SCRAPPER_NAME, set(files))
                logger.info('Removed %d records for missing PDF files', count)
                return

            writer = RAGWriter(
                db=db,
                chunker=self.chunker,
                embeddings=self.embeddings,
                scrapper_name=SCRAPPER_NAME,
            )
            await writer.write(files, rewrite=self.rewrite)


def create_scrapper(arguments: list[str]) -> PDFScrapper:
    parser = create_parser()
    args = parser.parse_args(arguments)

    from parse_config import CHUNKER, DATABASE, EMBEDDINGS

    if DATABASE is None:
        parser.error('DATABASE must be configured in config.yaml')
    return PDFScrapper(
        database=DATABASE,
        embeddings=EMBEDDINGS,
        directory=args.docs,
        chunk_size=CHUNKER.chunk_size,
        chunk_overlap=CHUNKER.chunk_overlap,
        rewrite=args.rw,
        clear=args.cl,
        delete=args.d,
    )
