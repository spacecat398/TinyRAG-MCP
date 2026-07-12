"""检索器：从 chunk 中找出与 query 最相关的内容。"""

import logging
import math
import re
from collections import Counter

from rag_app.config import MAX_TOP_K


logger = logging.getLogger(__name__)


# 简单中文停用字：这些字太常见，不应该影响检索得分
CHINESE_STOP_CHARS = set(
    "的了呢吗嘛啊呀吧和与及或在是有一个这那就都也很更最为对从到中上下降被把而并着过"
    "什么怎么为什么哪里哪个哪些多少是否"
)


def extract_english_words(text: str) -> list[str]:
    """提取英文/数字词。"""
    return re.findall(r"[a-zA-Z0-9]+", text.lower())


def extract_chinese_sequences(text: str) -> list[str]:
    """提取连续中文片段。"""
    return re.findall(r"[\u4e00-\u9fff]+", text)


def remove_stop_chars(text: str) -> str:
    """去掉中文停用字。"""
    return "".join(ch for ch in text if ch not in CHINESE_STOP_CHARS)


def make_ngrams(text: str, min_n: int = 2, max_n: int = 4) -> list[str]:
    """把中文字符串切成 2~4 字短语。"""
    tokens = []

    length = len(text)

    for n in range(min_n, max_n + 1):
        if length < n:
            continue

        for i in range(0, length - n + 1):
            tokens.append(text[i:i + n])

    return tokens


def tokenize(text: str) -> list[str]:
    """中英文混合 tokenizer。

    改进点：
    1. 英文按单词；
    2. 中文不再只按单字；
    3. 中文去掉常见停用字；
    4. 中文生成 2~4 字短语，提高“小明”“宠物”这类词的权重。
    """
    tokens = []

    # 英文词
    tokens.extend(extract_english_words(text))

    # 中文短语
    chinese_sequences = extract_chinese_sequences(text)

    for seq in chinese_sequences:
        cleaned = remove_stop_chars(seq)

        if not cleaned:
            continue

        # 完整短语也加入
        if len(cleaned) >= 2:
            tokens.append(cleaned)

        # 2~4 字 ngram
        tokens.extend(make_ngrams(cleaned, min_n=2, max_n=4))

        # 对非停用字的单字，保留少量匹配能力
        for ch in cleaned:
            if ch not in CHINESE_STOP_CHARS:
                tokens.append(ch)

    return tokens


def score_text(query: str, text: str) -> float:
    """计算 query 和 text 的相关性分数。"""
    query_tokens = tokenize(query)
    text_tokens = tokenize(text)

    if not query_tokens or not text_tokens:
        return 0.0

    text_counter = Counter(text_tokens)

    score = 0.0

    for token in query_tokens:
        count = text_counter.get(token, 0)

        if count <= 0:
            continue

        # 词越长，越像明确短语，权重越高
        weight = max(len(token), 1) ** 2
        score += count * weight

    # 如果原问题中的关键连续短语直接出现在文本中，额外加分
    query_clean = remove_stop_chars("".join(extract_chinese_sequences(query)))

    if len(query_clean) >= 2 and query_clean in text:
        score += len(query_clean) * 10

    return score


def _validate_top_k(top_k: int) -> None:
    if isinstance(top_k, bool) or not isinstance(top_k, int):
        raise ValueError("top_k 必须是整数")
    if not 1 <= top_k <= MAX_TOP_K:
        raise ValueError(f"top_k 必须在 1 到 {MAX_TOP_K} 之间")


def retrieve_keyword(
    query: str,
    chunks: list[dict],
    top_k: int = 3,
    min_score_ratio: float = 0.2,
) -> list[dict]:
    """关键词检索：从 chunks 中找出与 query 字面匹配的片段。"""
    _validate_top_k(top_k)
    scored_chunks = []

    for chunk in chunks:
        score = score_text(query, chunk["text"])

        scored_chunks.append(
            {
                **chunk,
                "score": score,
            }
        )

    scored_chunks.sort(key=lambda item: item["score"], reverse=True)

    positive_chunks = [chunk for chunk in scored_chunks if chunk["score"] > 0]

    if not positive_chunks:
        return []

    best_score = positive_chunks[0]["score"]
    min_score = best_score * min_score_ratio

    filtered_chunks = [
        chunk for chunk in positive_chunks
        if chunk["score"] >= min_score
    ]

    return filtered_chunks[:top_k]


def _cosine_similarity(a: list[float], b: list[float]) -> float:
    """计算余弦相似度。"""
    if not a or len(a) != len(b):
        raise ValueError("embedding 向量维度不一致")
    if any(
        not isinstance(value, (int, float))
        or isinstance(value, bool)
        or not math.isfinite(value)
        for value in [*a, *b]
    ):
        raise ValueError("embedding 向量包含无效数值")
    scale_a = max(abs(value) for value in a)
    scale_b = max(abs(value) for value in b)
    if scale_a == 0 or scale_b == 0:
        return 0.0
    scaled_a = [value / scale_a for value in a]
    scaled_b = [value / scale_b for value in b]
    dot = sum(x * y for x, y in zip(scaled_a, scaled_b))
    norm_a = math.sqrt(sum(x * x for x in scaled_a))
    norm_b = math.sqrt(sum(y * y for y in scaled_b))
    if norm_a == 0 or norm_b == 0:
        return 0.0
    return dot / (norm_a * norm_b)


def retrieve_embedding(
    query: str,
    chunks: list[dict],
    top_k: int = 3,
    min_score_ratio: float = 0.2,
) -> list[dict]:
    """语义检索：用 embedding 向量余弦相似度检索。

    chunks 中每项必须包含 "embedding" 字段（预计算好的向量）。
    如果不含 embedding 字段，自动回退到关键词检索。
    """
    _validate_top_k(top_k)
    if not chunks or not all("embedding" in chunk for chunk in chunks):
        return retrieve_keyword(query, chunks, top_k, min_score_ratio)

    from rag_app.embedder import embed_query

    try:
        query_vector = embed_query(query)
    except Exception as e:
        logger.warning("embedding 检索不可用，回退关键词检索：%s", e)
        return retrieve_keyword(query, chunks, top_k, min_score_ratio)

    scored_chunks = []
    try:
        for chunk in chunks:
            score = _cosine_similarity(query_vector, chunk["embedding"])
            scored_chunks.append({**chunk, "score": round(score, 4)})
    except (TypeError, ValueError) as e:
        logger.warning("缓存向量无效，回退关键词检索：%s", e)
        return retrieve_keyword(query, chunks, top_k, min_score_ratio)

    scored_chunks.sort(key=lambda item: item["score"], reverse=True)

    positive_chunks = [c for c in scored_chunks if c["score"] > 0]
    if not positive_chunks:
        return []

    best_score = positive_chunks[0]["score"]
    min_score = best_score * min_score_ratio
    filtered = [c for c in positive_chunks if c["score"] >= min_score]
    return filtered[:top_k]


def retrieve(
    query: str,
    chunks: list[dict],
    top_k: int = 3,
    min_score_ratio: float = 0.2,
) -> list[dict]:
    """检索入口：优先使用语义检索，回退到关键词检索。"""
    _validate_top_k(top_k)
    if chunks and all("embedding" in chunk for chunk in chunks):
        return retrieve_embedding(query, chunks, top_k, min_score_ratio)
    return retrieve_keyword(query, chunks, top_k, min_score_ratio)
