"""持久化缓存层：将切块结果缓存到 data/processed/，避免每次查询重复加载和切块。"""

import json
import time
from pathlib import Path

from rag_app.config import (
    DEFAULT_CHUNK_OVERLAP,
    DEFAULT_CHUNK_SIZE,
    PROCESSED_DIR,
    RAW_DIR,
)
from rag_app.loader import load_documents
from rag_app.splitter import split_documents

_CACHE_FILE = PROCESSED_DIR / "chunks.json"
_META_FILE = PROCESSED_DIR / "meta.json"


def _raw_file_info() -> dict:
    """返回 raw 目录下每个文件的修改时间戳。

    用于判断缓存是否过期。
    """
    raw_path = Path(RAW_DIR)
    if not raw_path.exists():
        return {}
    info = {}
    for f in sorted(raw_path.glob("*")):
        if f.is_file():
            info[f.name] = f.stat().st_mtime
    return info


def _cache_key() -> dict:
    """生成缓存标识：文件列表 + 切块参数。"""
    return {
        "files": _raw_file_info(),
        "chunk_size": DEFAULT_CHUNK_SIZE,
        "overlap": DEFAULT_CHUNK_OVERLAP,
    }


def _is_cache_fresh() -> bool:
    """判断缓存是否仍然有效。"""
    if not _CACHE_FILE.exists() or not _META_FILE.exists():
        return False
    try:
        old_meta = json.loads(_META_FILE.read_text(encoding="utf-8"))
    except (json.JSONDecodeError, OSError):
        return False
    return old_meta == _cache_key()


def _build_embeddings(chunks: list[dict]) -> list[dict]:
    """为每个 chunk 计算并附加 embedding 向量。"""
    from rag_app.embedder import embed

    texts = [c["text"] for c in chunks]
    try:
        vectors = embed(texts)
    except Exception as e:
        # API key 未配置、网络失败或端点异常时跳过 embedding
        print(f"[cache] embedding 不可用，跳过：{e}")
        return chunks

    result = []
    for chunk, vector in zip(chunks, vectors):
        result.append({**chunk, "embedding": vector})
    return result


def _save_cache(chunks: list[dict]) -> None:
    """将切块结果写入磁盘（含 embedding 向量）。"""
    PROCESSED_DIR.mkdir(parents=True, exist_ok=True)

    chunks_with_embeddings = _build_embeddings(chunks)

    _CACHE_FILE.write_text(
        json.dumps(chunks_with_embeddings, ensure_ascii=False, indent=2),
        encoding="utf-8",
    )
    _META_FILE.write_text(
        json.dumps(_cache_key(), ensure_ascii=False, indent=2),
        encoding="utf-8",
    )


def _load_cache() -> list[dict] | None:
    """从磁盘加载缓存，如果不存在或过期返回 None。"""
    if not _is_cache_fresh():
        return None
    try:
        return json.loads(_CACHE_FILE.read_text(encoding="utf-8"))
    except (json.JSONDecodeError, OSError):
        return None


def get_chunks(force_rebuild: bool = False) -> list[dict]:
    """获取切块结果（优先从缓存加载）。

    Args:
        force_rebuild: 为 True 时强制重新加载和切块
    """
    if not force_rebuild:
        cached = _load_cache()
        if cached is not None:
            return cached

    chunks = split_documents(
        load_documents(str(RAW_DIR)),
        chunk_size=DEFAULT_CHUNK_SIZE,
        overlap=DEFAULT_CHUNK_OVERLAP,
    )
    _save_cache(chunks)
    return _load_cache() or chunks


def ensure_embeddings(chunks: list[dict]) -> list[dict]:
    """确保 chunks 包含 embedding，如果没有则补算并更新缓存。"""
    if chunks and "embedding" in chunks[0]:
        return chunks
    result = _build_embeddings(chunks)
    if result and "embedding" in result[0]:
        _CACHE_FILE.write_text(
            json.dumps(result, ensure_ascii=False, indent=2),
            encoding="utf-8",
        )
    return result
