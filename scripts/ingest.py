"""将 data/raw 下的文档加载、切块（占位演示）。

骨架阶段：仅打印统计，不写持久化。
后续会在这里把切块写入 data/processed/，再向量化、入库。

用法：python scripts/ingest.py
"""
import sys
from pathlib import Path

PROJECT_ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(PROJECT_ROOT))

from rag_app.config import RAW_DIR  # noqa: E402
from rag_app.loader import load_documents  # noqa: E402
from rag_app.splitter import split_documents  # noqa: E402


def main():
    docs = load_documents(RAW_DIR)
    chunks = split_documents(docs)
    print(f"读取 {len(docs)} 个文档，生成 {len(chunks)} 个块。")


if __name__ == "__main__":
    main()
