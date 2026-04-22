#  Manifold API
import os
from pathlib import Path

from dotenv import load_dotenv

load_dotenv()

BASE_URL = "https://manifold.markets/api/v0"
MAX_RETRIES = 5
BACKOFF_FACTOR = 1.5
TIMEOUT = 30


def _to_int(value: str | None, default: int) -> int:
    try:
        return int(value) if value is not None else default
    except ValueError:
        return default


def _to_bool(value: str | None, default: bool) -> bool:
    if value is None:
        return default
    return value.lower() in {"1", "true", "yes", "on"}

# Environment settings
POSTGRES_URI = os.environ.get("POSTGRES_URI")
INTERNAL_API_BASE_URL = os.environ.get("INTERNAL_API_BASE_URL", "http://127.0.0.1:8000")
INTERNAL_API_KEY = os.environ.get("INTERNAL_API_KEY")
INTERNAL_API_KEY_HEADER = os.environ.get("INTERNAL_API_KEY_HEADER", "X-API-Key")
INTERNAL_API_CERT_PATH = os.environ.get("INTERNAL_API_CERT_PATH")
INTERNAL_API_TIMEOUT = _to_int(os.environ.get("INTERNAL_API_TIMEOUT"), TIMEOUT)
INTERNAL_API_DISABLE_SSL_VERIFY = _to_bool(
    os.environ.get("INTERNAL_API_DISABLE_SSL_VERIFY"),
    False,
)
EMBEDDING_MODEL_NAME = os.environ.get("EMBEDDING_MODEL_NAME", "BAAI/bge-m3")
EMBEDDING_MODEL_VERSION = os.environ.get("EMBEDDING_MODEL_VERSION", "v1")
EMBEDDING_BATCH_SIZE = _to_int(os.environ.get("EMBEDDING_BATCH_SIZE"), 128)
EMBEDDING_DEVICE = os.environ.get("EMBEDDING_DEVICE")
EMBEDDING_MAX_SEQ_LENGTH = _to_int(os.environ.get("EMBEDDING_MAX_SEQ_LENGTH"), 512)

# ETL defaults
USER_PAGE_SIZE = 1000
USER_BATCH_SIZE = 500
USER_CREATED_SINCE = "2024-07-06"

BET_PAGE_SIZE = 1000
BET_BATCH_SIZE = 5000
BET_CREATED_SINCE = "2024-07-06"
BET_START_BEFORE = '8Q5zsRtLIQyR'

CONTRACT_PAGE_SIZE = 1000
CONTRACT_BATCH_SIZE = 1000
CONTRACT_CREATED_SINCE = "2024-07-06"
CONTRACT_START_BEFORE = None

COMMENT_PAGE_SIZE = 1000
COMMENT_BATCH_SIZE = 1000
COMMENT_CREATED_SINCE = "2024-07-06"
COMMENT_START_BEFORE = None

# Logging
LOG_DIR = Path(os.environ.get("LOG_DIR", "logs"))
