import os
import yaml
import logging
import pydantic

from schemas import PromptsListStructure, EmbeddingAndRerankerConfig, ChunkerConfig, DatabaseConfig


logging.basicConfig(level=logging.DEBUG)
logger = logging.getLogger(__name__)

def get_bool(env_name) -> bool | None:
    value = os.getenv(env_name)
    if value is None:
        return None
    return value.lower() in ('true', '1', 'yes', 'on')

with open('config.yaml', 'r', encoding='utf-8') as file:
    config = yaml.safe_load(file)

PORT             = os.getenv('PORT') or config.get('PORT', 8080)
HOST             = os.getenv('HOST') or config.get('HOST', '127.0.0.1')
USE_HTTP         = get_bool('USE_HTTP') or config.get('USE_HTTP', False)
USE_MCP          = get_bool('USE_MCP') or config.get('USE_MCP', False)
HOST_SIMPLE_HTML = get_bool('HOST_SIMPLE_HTML') or config.get('HOST_SIMPLE_HTML', False)

if not USE_MCP:
    logging.warning('MCP is not enabled')
if not USE_HTTP:
    logging.warning('HTTP is not enabled')

try:
    PROMPTS: PromptsListStructure | None = PromptsListStructure.model_validate(config.get('PROMPTS'))
except pydantic.ValidationError as exc:
    logger.error(f"PROMPTS READING: {repr(exc.errors()[0]['type'])}")
    PROMPTS = None

EMBEDDINGS: EmbeddingAndRerankerConfig = EmbeddingAndRerankerConfig.model_validate(config.get('EMBEDDINGS'))
RERANKER:   EmbeddingAndRerankerConfig = EmbeddingAndRerankerConfig.model_validate(config.get('RERANKER'))
CHUNKER:    ChunkerConfig = ChunkerConfig.model_validate(config.get('CHUNKER'))

DATABASE_ENV = {
    'host': 'DB_HOST',
    'port': 'DB_PORT',
    'dbname': 'DB_NAME',
    'username': 'DB_USER',
    'password': 'DB_PASSWORD',
    'table_name': 'DB_TABLE_NAME',
    'vector_dim': 'DB_VECTOR_DIM',
}

DATABASE: DatabaseConfig | None = None
if config.get('DATABASE') is not None:
    DATABASE = DatabaseConfig.model_validate(
        config['DATABASE'] | {field: os.environ[env] for field, env in DATABASE_ENV.items() if os.getenv(env)}
    )

logger.debug(f'DATABASE: {DATABASE}')
logger.debug(f'EMBEDDINGS: {EMBEDDINGS}')
logger.debug(f'RERANKER: {RERANKER}')
logger.debug(f'PROMPTS: {PROMPTS}')
