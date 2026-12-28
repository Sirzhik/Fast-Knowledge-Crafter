from typing import Self

from pgvector.sqlalchemy import VECTOR
from sqlalchemy import URL, Column, Identity, Integer, MetaData, Table, Text, delete, func, insert, select, text
from sqlalchemy.dialects.postgresql import JSONB
from sqlalchemy.ext.asyncio import create_async_engine

from rag.schemas import Record, RecordCreate, RecordMatch
from schemas import DatabaseConfig


class RAGDBController:
    def __init__(self, config: DatabaseConfig):
        self.config = config
        url = URL.create(
            drivername='postgresql+asyncpg',
            username=config.username,
            password=config.password.get_secret_value() if config.password else None,
            host=config.host,
            port=config.port,
            database=config.dbname,
        )
        self.engine = create_async_engine(url, pool_pre_ping=True)
        self.table = Table(
            config.table_name,
            MetaData(),
            Column('id', Integer, Identity(), primary_key=True),
            Column('text', Text, nullable=False),
            Column('vector', VECTOR(config.vector_dim), nullable=False),
            Column('metadata', JSONB, nullable=False, server_default=text("'{}'::jsonb")),
        )

    async def init_table(self) -> None:
        async with self.engine.begin() as connection:
            await connection.execute(text('CREATE EXTENSION IF NOT EXISTS vector'))
            await connection.run_sync(self.table.metadata.create_all)

    async def create_record(self, record: RecordCreate) -> Record:
        # include= keeps the id of a passed Record from overriding the generated one
        values = record.model_dump(include=set(RecordCreate.model_fields))
        statement = insert(self.table).values(values).returning(self.table)
        async with self.engine.begin() as connection:
            row = (await connection.execute(statement)).one()
        return Record.model_validate(dict(row._mapping))

    async def get_scrapper_sources(self, scrapper: str) -> set[str]:
        metadata = self.table.c.metadata
        statement = select(metadata['source'].astext).where(
            metadata['scrapper'].astext == scrapper,
            func.jsonb_typeof(metadata['source']) == 'string',
        ).distinct()
        async with self.engine.connect() as connection:
            return set((await connection.execute(statement)).scalars())

    async def replace_scrapper_document(
        self, scrapper: str, source: str, records: list[RecordCreate]
    ) -> None:
        if not records:
            raise ValueError('A document must contain at least one record')
        for record in records:
            if record.metadata.get('scrapper') != scrapper or record.metadata.get('source') != source:
                raise ValueError('Record metadata does not match the document')

        metadata = self.table.c.metadata
        statement = delete(self.table).where(
            metadata['scrapper'].astext == scrapper,
            metadata['source'].astext == source,
        )
        values = []
        for record in records:
            values.append(record.model_dump(include=set(RecordCreate.model_fields)))
        async with self.engine.begin() as connection:
            await connection.execute(statement)
            await connection.execute(insert(self.table), values)

    async def clear_missing_scrapper_documents(self, scrapper: str, sources: set[str]) -> int:
        metadata = self.table.c.metadata
        statement = delete(self.table).where(
            metadata['scrapper'].astext == scrapper,
            func.jsonb_typeof(metadata['source']) == 'string',
        )
        if sources:
            statement = statement.where(metadata['source'].astext.not_in(sources))
        async with self.engine.begin() as connection:
            result = await connection.execute(statement)
            return result.rowcount

    async def delete_scrapper_records(self, scrapper: str) -> int:
        statement = delete(self.table).where(self.table.c.metadata['scrapper'].astext == scrapper)
        async with self.engine.begin() as connection:
            result = await connection.execute(statement)
            return result.rowcount

    async def get_record(self, record_id: int) -> Record | None:
        statement = select(self.table).where(self.table.c.id == record_id)
        async with self.engine.connect() as connection:
            row = (await connection.execute(statement)).one_or_none()
        return None if row is None else Record.model_validate(dict(row._mapping))

    async def search_similar(self, vector: list[float], k: int) -> list[RecordMatch]:
        if k < 1:
            raise ValueError(f'k must be a positive integer, got {k}')

        distance = self.table.c.vector.cosine_distance(vector).label('distance')
        statement = select(self.table, distance).order_by(distance, self.table.c.id).limit(k)
        async with self.engine.connect() as connection:
            rows = (await connection.execute(statement)).all()
        return [RecordMatch.model_validate(dict(row._mapping)) for row in rows]

    async def search_similar_text(self, text: str, embedder, k: int) -> list[RecordMatch]:
        if not text.strip():
            raise ValueError('text must not be empty')
        vector = embedder.embed_query(text)
        return await self.search_similar(vector, k)

    def rerank_matches(
        self,
        query: str,
        matches: list[RecordMatch],
        reranker,
        k: int,
    ) -> list[RecordMatch]:
        if not query.strip():
            raise ValueError('query must not be empty')
        if k < 1:
            raise ValueError(f'k must be a positive integer, got {k}')
        if not matches:
            return []

        ranked = reranker.rank(
            query,
            [match.text for match in matches],
            top_k=min(k, len(matches)),
            return_documents=False,
        )
        return [matches[result['corpus_id']] for result in ranked]

    async def search_and_rerank(
        self,
        query: str,
        embedder,
        reranker,
        embedding_count: int,
        final_count: int,
    ) -> list[RecordMatch]:
        if embedding_count < 1:
            raise ValueError(f'embedding_count must be a positive integer, got {embedding_count}')
        if final_count < 1:
            raise ValueError(f'final_count must be a positive integer, got {final_count}')

        matches = await self.search_similar_text(query, embedder, embedding_count)
        return self.rerank_matches(query, matches, reranker, final_count)

    async def delete_record(self, record_id: int) -> bool:
        statement = delete(self.table).where(self.table.c.id == record_id).returning(self.table.c.id)
        async with self.engine.begin() as connection:
            deleted_id = (await connection.execute(statement)).scalar_one_or_none()
        return deleted_id is not None

    async def close(self) -> None:
        await self.engine.dispose()

    async def __aenter__(self) -> Self:
        return self

    async def __aexit__(self, *exc_info) -> None:
        await self.close()
