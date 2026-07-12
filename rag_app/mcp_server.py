"""MCP 服务器：将 RAG 知识库暴露为 MCP 工具，供 agent 调用。"""

import sys
from pathlib import Path

# 确保项目根目录在 sys.path 中
_project_root = Path(__file__).resolve().parent.parent
if str(_project_root) not in sys.path:
    sys.path.insert(0, str(_project_root))

from mcp.server.fastmcp import FastMCP

from rag_app.cache import ensure_embeddings, get_chunks
from rag_app.config import DEFAULT_TOP_K, RAW_DIR
from rag_app.generator import generate_answer
from rag_app.loader import load_documents
from rag_app.retriever import retrieve

mcp = FastMCP("tinyrag", instructions="轻量级本地知识库。使用 query_knowledge_base 查询知识库中的内容。")


def _current_chunks() -> list[dict]:
    """获取当前磁盘文档对应的最新缓存。"""
    return ensure_embeddings(get_chunks())


@mcp.tool()
def query_knowledge_base(question: str) -> str:
    """从本地知识库中查找与问题最相关的内容并生成答案。

    Args:
        question: 用户问题，如"小明的宠物叫什么？"
    """
    retrieved = retrieve(
        query=question,
        chunks=_current_chunks(),
        top_k=DEFAULT_TOP_K,
    )
    answer = generate_answer(query=question, retrieved_chunks=retrieved)
    return answer


@mcp.tool()
def list_documents() -> str:
    """列出知识库中的所有文档。"""
    docs = load_documents(str(RAW_DIR))
    if not docs:
        return "知识库中暂无文档。"
    lines = [f"- {d['source']}（{len(d['text'])} 字）" for d in docs]
    return "知识库文档：\n" + "\n".join(lines)


@mcp.tool()
def search_relevant_chunks(question: str, top_k: int = 3) -> str:
    """搜索与问题最相关的知识片段（不经过生成器，返回原文）。

    Args:
        question: 搜索关键词
        top_k: 返回片段数量（默认 3）
    """
    retrieved = retrieve(
        query=question,
        chunks=_current_chunks(),
        top_k=top_k,
    )
    if not retrieved:
        return "未找到相关片段。"
    lines = []
    for i, c in enumerate(retrieved, 1):
        lines.append(f"[{i}] 来源：{c['source']}（chunk {c['chunk_id']}，score {c['score']:.1f}）")
        lines.append(c["text"])
        lines.append("")
    return "\n".join(lines)


def main():
    mcp.run(transport="stdio")


if __name__ == "__main__":
    main()
