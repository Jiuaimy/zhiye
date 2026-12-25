"""项目路径，统一以 zhiye-practice 为根目录。"""

import os
from pathlib import Path

PROJECT_ROOT = Path(__file__).resolve().parents[1]
KNOWLEDGE_DIR = PROJECT_ROOT / "knowledge"
MODEL_DIR = KNOWLEDGE_DIR / "models" / "bge-m3-int8"
INDEX_DIR = Path(os.getenv("ZHIYE_INDEX_DIR", str(KNOWLEDGE_DIR / "indexes" / "bge-m3")))
