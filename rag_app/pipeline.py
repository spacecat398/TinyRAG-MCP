"""RAG 完整问答流程：加载 → 切块 → 检索 → 生成。

把原本散在 scripts/query.py、scripts/eval.py 里的流程统一到这里，
方便以后升级 embedding / retriever / generator 时只改一处。
scripts/query.py 和 scripts/eval.py 都通过 answer_question(question) 调用本模块。
"""
from rag_app.cache import ensure_embeddings, get_chunks
from rag_app.config import DEFAULT_TOP_K
from rag_app.generator import generate_answer
from rag_app.retriever import retrieve


def answer_question(question: str) -> tuple[str, list[dict]]:
    """运行一次完整 RAG 流程。

    步骤：
    1. 从缓存获取切块（首次运行时自动加载 + 切块 + 缓存）
    2. 确保 embedding 可用（API 已配置时自动补算）
    3. 检索最相关片段
    4. 调用生成器得到答案

    Returns:
        (answer, references)
        - answer: str，生成器产出的答案
        - references: list[dict]，检索命中的片段
    """
    chunks = get_chunks()
    chunks = ensure_embeddings(chunks)
    retrieved_chunks = retrieve(
        query=question,
        chunks=chunks,
        top_k=DEFAULT_TOP_K,
    )
    answer = generate_answer(
        query=question,
        retrieved_chunks=retrieved_chunks,
    )
    return answer, retrieved_chunks
