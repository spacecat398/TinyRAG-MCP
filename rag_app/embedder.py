"""Embedding 客户端：调用 OpenAI 兼容的 embedding API 将文本转为向量。"""

import math
from json import JSONDecodeError

import httpx

from rag_app.config import (
    EMBEDDING_API_KEY,
    EMBEDDING_BASE_URL,
    EMBEDDING_MODEL,
    ENABLE_REMOTE_EMBEDDINGS,
)


def embed(texts: list[str]) -> list[list[float]]:
    """将文本列表转为向量。

    Args:
        texts: 要编码的文本列表

    Returns:
        list[list[float]]，每个文本对应一个向量

    Raises:
        ValueError: API key 未配置或 API 返回错误
    """
    if not ENABLE_REMOTE_EMBEDDINGS:
        raise ValueError(
            "远程 embedding 未启用；如需启用，请设置 "
            "TINYRAG_ENABLE_REMOTE_EMBEDDINGS=true"
        )

    if not EMBEDDING_API_KEY:
        raise ValueError("OPENAI_API_KEY 未配置，请在 .env 中设置或通过环境变量传入")

    if not texts:
        return []

    try:
        response = httpx.post(
            f"{EMBEDDING_BASE_URL.rstrip('/')}/embeddings",
            headers={
                "Authorization": f"Bearer {EMBEDDING_API_KEY}",
                "Content-Type": "application/json",
            },
            json={
                "model": EMBEDDING_MODEL,
                "input": texts,
            },
            timeout=30.0,
        )
    except httpx.HTTPError as e:
        raise ValueError(f"Embedding API 调用失败：{e}") from e

    if response.status_code != 200:
        raise ValueError(f"Embedding API 返回错误 (HTTP {response.status_code})")

    try:
        data = response.json()
    except JSONDecodeError as e:
        raise ValueError("Embedding API 返回非 JSON 内容") from e

    items = data.get("data") if isinstance(data, dict) else None
    if not isinstance(items, list) or len(items) != len(texts):
        raise ValueError("Embedding API 返回的向量数量与输入数量不一致")

    indices = [item.get("index") for item in items if isinstance(item, dict)]
    if (
        len(indices) != len(items)
        or any(not isinstance(index, int) or isinstance(index, bool) for index in indices)
        or set(indices) != set(range(len(texts)))
    ):
        raise ValueError("Embedding API 返回了无效或重复的向量索引")

    ordered = sorted(items, key=lambda item: item["index"])
    vectors = [item.get("embedding") for item in ordered]
    dimensions = set()
    for vector in vectors:
        if (
            not isinstance(vector, list)
            or not vector
            or any(
                not isinstance(value, (int, float))
                or isinstance(value, bool)
                or not math.isfinite(value)
                for value in vector
            )
        ):
            raise ValueError("Embedding API 返回了无效向量")
        dimensions.add(len(vector))
    if len(dimensions) != 1:
        raise ValueError("Embedding API 返回的向量维度不一致")

    return [[float(value) for value in vector] for vector in vectors]


def embed_query(query: str) -> list[float]:
    """将单个查询转为向量。"""
    results = embed([query])
    return results[0] if results else []
