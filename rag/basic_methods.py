from typing import Self

from pgvector.sqlalchemy import VECTOR
from sqlalchemy import URL, Column, Identity, Integer, MetaData, Table, Text, delete, insert, select, text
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

    async def get_record(self, record_id: int) -> Record | None:
        statement = select(self.table).where(self.table.c.id == record_id)
        async with self.engine.connect() as connection:
            row = (await connection.execute(statement)).one_or_none()
        return None if row is None else Record.model_validate(dict(row._mapping))

    async def search_similar(self, vector: list[float], k: int) -> list[RecordMatch]:
        """Return up to k records ordered by cosine distance, closest first."""
        if k < 1:
            raise ValueError(f'k must be a positive integer, got {k}')

        distance = self.table.c.vector.cosine_distance(vector).label('distance')
        statement = select(self.table, distance).order_by(distance, self.table.c.id).limit(k)
        async with self.engine.connect() as connection:
            rows = (await connection.execute(statement)).all()
        return [RecordMatch.model_validate(dict(row._mapping)) for row in rows]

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
