"""全局配置：项目路径、默认值。"""

import os
from pathlib import Path

from dotenv import load_dotenv

# 项目根目录 = config.py 所在目录的父目录
PROJECT_ROOT = Path(__file__).resolve().parent.parent
load_dotenv(PROJECT_ROOT / ".env")

# 数据目录
RAW_DIR = PROJECT_ROOT / "data" / "raw"
PROCESSED_DIR = PROJECT_ROOT / "data" / "processed"

# 切块默认值
DEFAULT_CHUNK_SIZE = 500
DEFAULT_CHUNK_OVERLAP = 80
DEFAULT_TOP_K = 3
MAX_TOP_K = 20

# Embedding 配置（从环境变量读取）
ENABLE_REMOTE_EMBEDDINGS = os.environ.get(
    "TINYRAG_ENABLE_REMOTE_EMBEDDINGS", ""
).lower() in {"1", "true", "yes", "on"}
EMBEDDING_API_KEY = os.environ.get("OPENAI_API_KEY", "")
EMBEDDING_BASE_URL = os.environ.get("OPENAI_BASE_URL", "https://api.openai.com/v1")
EMBEDDING_MODEL = os.environ.get("EMBEDDING_MODEL", "text-embedding-3-small")
