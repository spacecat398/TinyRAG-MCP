"""项目入口：演示 loader + splitter 的端到端流程。

用法：python main.py
"""
import sys
from pathlib import Path

PROJECT_ROOT = Path(__file__).resolve().parent
sys.path.insert(0, str(PROJECT_ROOT))

from rag_app.config import (  # noqa: E402
    DEFAULT_CHUNK_OVERLAP,
    DEFAULT_CHUNK_SIZE,
    RAW_DIR,
)
from rag_app.loader import load_documents  # noqa: E402
from rag_app.splitter import split_documents  # noqa: E402


def main():
    print(f"读取目录：{RAW_DIR}")
    docs = load_documents(str(RAW_DIR))
    print(f"文档数量：{len(docs)}")
    for doc in docs:
        print(f"  - {doc['source']}（{len(doc['text'])} 字符）")

    chunks = split_documents(docs, DEFAULT_CHUNK_SIZE, DEFAULT_CHUNK_OVERLAP)
    print(
        f"切块数量：{len(chunks)}"
        f"（chunk_size={DEFAULT_CHUNK_SIZE}, overlap={DEFAULT_CHUNK_OVERLAP}）"
    )


if __name__ == "__main__":
    main()
