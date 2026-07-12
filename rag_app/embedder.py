"""Embedding 客户端：调用 OpenAI 兼容的 embedding API 将文本转为向量。"""

import os
from json import JSONDecodeError

import httpx

from rag_app.config import EMBEDDING_API_KEY, EMBEDDING_BASE_URL, EMBEDDING_MODEL


def embed(texts: list[str]) -> list[list[float]]:
    """将文本列表转为向量。

    Args:
        texts: 要编码的文本列表

    Returns:
        list[list[float]]，每个文本对应一个向量

    Raises:
        ValueError: API key 未配置或 API 返回错误
    """
    api_key = EMBEDDING_API_KEY or os.environ.get("OPENAI_API_KEY", "")
    base_url = EMBEDDING_BASE_URL or os.environ.get("OPENAI_BASE_URL", "https://api.openai.com/v1")
    model = EMBEDDING_MODEL or os.environ.get("EMBEDDING_MODEL", "text-embedding-3-small")

    if not api_key:
        raise ValueError("OPENAI_API_KEY 未配置，请在 .env 中设置或通过环境变量传入")

    if not texts:
        return []

    try:
        response = httpx.post(
            f"{base_url.rstrip('/')}/embeddings",
            headers={
                "Authorization": f"Bearer {api_key}",
                "Content-Type": "application/json",
            },
            json={
                "model": model,
                "input": texts,
            },
            timeout=30.0,
        )
    except httpx.HTTPError as e:
        raise ValueError(f"Embedding API 调用失败：{e}") from e

    if response.status_code != 200:
        raise ValueError(
            f"Embedding API 返回错误 (HTTP {response.status_code}): {response.text}"
        )

    try:
        data = response.json()
    except JSONDecodeError as e:
        raise ValueError(f"Embedding API 返回非 JSON 内容：{response.text}") from e
    # 按输入顺序排列
    ordered = sorted(data["data"], key=lambda x: x["index"])
    return [item["embedding"] for item in ordered]


def embed_query(query: str) -> list[float]:
    """将单个查询转为向量。"""
    results = embed([query])
    return results[0] if results else []
