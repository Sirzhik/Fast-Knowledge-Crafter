import importlib
import unittest
from unittest.mock import AsyncMock, MagicMock, patch

from sqlalchemy.dialects import postgresql

from modules import BaseModule, get_module
RAGWriter = importlib.import_module('pdf_module.rag_writer').RAGWriter
from rag.basic_methods import RAGDBController
from rag.schemas import RecordCreate
from schemas import DatabaseConfig, EmbeddingAndRerankerConfig


class ModuleRegistrationTests(unittest.TestCase):
    def test_pdf_entry_point_exposes_module_factory(self):
        plugin = get_module('pdf')
        self.assertTrue(issubclass(plugin.PDFModule, BaseModule))
        self.assertTrue(callable(plugin.create_module))

    def test_missing_module_is_reported(self):
        with self.assertRaisesRegex(ValueError, 'is not installed'):
            get_module('missing-module')


class ModuleStorageTests(unittest.IsolatedAsyncioTestCase):
    async def test_writer_uses_module_metadata_and_skips_existing_sources(self):
        db = MagicMock()
        db.get_module_sources = AsyncMock(return_value={'existing.pdf'})
        db.replace_module_document = AsyncMock()
        writer = RAGWriter(
            db=db,
            chunker=MagicMock(),
            embeddings=EmbeddingAndRerankerConfig(provider='huggingface', model='test'),
            module_name='pdf',
        )
        with patch.object(writer, '_create_chunks', return_value=['passage']), \
             patch.object(writer, '_create_vectors', return_value=[[1.0]]):
            await writer.write(['existing.pdf', 'new.pdf'], rewrite=False)

        db.get_module_sources.assert_awaited_once_with('pdf')
        db.replace_module_document.assert_awaited_once()
        module, source, records = db.replace_module_document.await_args.args
        self.assertEqual((module, source), ('pdf', 'new.pdf'))
        self.assertEqual(records[0].metadata, {'source': 'new.pdf', 'module': 'pdf'})

    async def test_database_queries_target_module_metadata(self):
        controller = RAGDBController(DatabaseConfig(dbname='test', username='test'))
        connection = MagicMock()
        result = MagicMock()
        result.scalars.return_value = ['a.pdf']
        result.rowcount = 1
        connection.execute = AsyncMock(return_value=result)
        context = MagicMock()
        context.__aenter__ = AsyncMock(return_value=connection)
        context.__aexit__ = AsyncMock(return_value=False)
        controller.engine = MagicMock()
        controller.engine.connect.return_value = context
        controller.engine.begin.return_value = context

        self.assertEqual(await controller.get_module_sources('pdf'), {'a.pdf'})
        record = RecordCreate(text='passage', vector=[1.0], metadata={'module': 'pdf', 'source': 'a.pdf'})
        await controller.replace_module_document('pdf', 'a.pdf', [record])
        await controller.clear_missing_module_documents('pdf', {'a.pdf'})
        await controller.delete_module_records('pdf')
        statements = [call.args[0] for call in connection.execute.await_args_list]
        for statement in (statements[0], statements[1], statements[3], statements[4]):
            parameters = statement.compile(dialect=postgresql.dialect()).params
            self.assertIn('module', parameters.values())
            self.assertIn('pdf', parameters.values())

        invalid = record.model_copy(update={'metadata': {'module': 'other', 'source': 'a.pdf'}})
        with self.assertRaisesRegex(ValueError, 'metadata does not match'):
            await controller.replace_module_document('pdf', 'a.pdf', [invalid])


if __name__ == '__main__':
    unittest.main()
