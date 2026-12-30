"""项目路径，可通过环境变量指定模型与索引目录。"""

import os
from pathlib import Path

from dotenv import load_dotenv

PROJECT_ROOT = Path(__file__).resolve().parents[1]
load_dotenv(PROJECT_ROOT / ".env")
KNOWLEDGE_DIR = PROJECT_ROOT / "knowledge"
EMBEDDINGS_DIR = Path(os.getenv("ZHIYE_EMBEDDINGS_DIR", str(KNOWLEDGE_DIR / "models")))
RERANKER_DIR = EMBEDDINGS_DIR / "reranker-v2-m3-int8"
MODEL_DIR = EMBEDDINGS_DIR / "bge-m3-int8"
INDEX_DIR = Path(os.getenv("ZHIYE_INDEX_DIR", str(KNOWLEDGE_DIR / "indexes" / "bge-m3")))
