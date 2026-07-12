"""持久化缓存层：缓存切块和可选 embedding，避免重复处理文档。"""

import hashlib
import json
import logging
import math
import os
import tempfile
import time
from contextlib import contextmanager
from pathlib import Path

from rag_app.config import (
    DEFAULT_CHUNK_OVERLAP,
    DEFAULT_CHUNK_SIZE,
    EMBEDDING_BASE_URL,
    EMBEDDING_MODEL,
    ENABLE_REMOTE_EMBEDDINGS,
    PROCESSED_DIR,
    RAW_DIR,
)
from rag_app.loader import load_documents
from rag_app.splitter import split_documents


logger = logging.getLogger(__name__)

_CACHE_FILE = PROCESSED_DIR / "chunks.json"
_META_FILE = PROCESSED_DIR / "meta.json"
_LOCK_FILE = PROCESSED_DIR / ".cache.lock"
_LOCK_TIMEOUT_SECONDS = 45.0
_EMBEDDING_RETRY_SECONDS = 60.0
_embedding_retry_after = 0.0


def _raw_file_info() -> dict:
    """返回所有源文档的稳定指纹。"""
    raw_path = Path(RAW_DIR)
    if not raw_path.exists():
        return {}

    for attempt in range(3):
        try:
            info = {}
            for file_path in sorted(raw_path.glob("*.txt")):
                if not file_path.is_file():
                    continue
                content = file_path.read_bytes()
                stat = file_path.stat()
                info[file_path.name] = {
                    "mtime_ns": stat.st_mtime_ns,
                    "size": stat.st_size,
                    "sha256": hashlib.sha256(content).hexdigest(),
                }
            return info
        except (FileNotFoundError, PermissionError):
            if attempt == 2:
                raise
            time.sleep(0.01)
    return {}


def _cache_key(file_info: dict | None = None) -> dict:
    """生成缓存标识：源文件、切块参数和 embedding 配置。"""
    embedding_config = {"enabled": ENABLE_REMOTE_EMBEDDINGS}
    if ENABLE_REMOTE_EMBEDDINGS:
        embedding_config.update(
            {
                "base_url_sha256": hashlib.sha256(
                    EMBEDDING_BASE_URL.encode("utf-8")
                ).hexdigest(),
                "model": EMBEDDING_MODEL,
            }
        )
    return {
        "files": _raw_file_info() if file_info is None else file_info,
        "chunk_size": DEFAULT_CHUNK_SIZE,
        "overlap": DEFAULT_CHUNK_OVERLAP,
        "embedding": embedding_config,
    }


def _is_cache_fresh(cache_key: dict | None = None) -> bool:
    if not _CACHE_FILE.exists() or not _META_FILE.exists():
        return False
    try:
        old_meta = json.loads(_META_FILE.read_text(encoding="utf-8"))
    except (json.JSONDecodeError, OSError):
        return False
    return old_meta == (_cache_key() if cache_key is None else cache_key)


def _has_valid_embeddings(chunks: list[dict]) -> bool:
    if not chunks:
        return True

    dimension = None
    for chunk in chunks:
        vector = chunk.get("embedding")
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
            return False
        if dimension is None:
            dimension = len(vector)
        elif len(vector) != dimension:
            return False
    return True


def _has_valid_chunk_schema(chunks: object) -> bool:
    if not isinstance(chunks, list):
        return False
    return all(
        isinstance(chunk, dict)
        and isinstance(chunk.get("source"), str)
        and isinstance(chunk.get("text"), str)
        and isinstance(chunk.get("chunk_id"), int)
        and not isinstance(chunk.get("chunk_id"), bool)
        and chunk["chunk_id"] >= 1
        for chunk in chunks
    )


def _build_embeddings(chunks: list[dict]) -> list[dict]:
    """尝试附加 embedding；失败时完整保留原始 chunks。"""
    global _embedding_retry_after

    if not ENABLE_REMOTE_EMBEDDINGS or not chunks:
        return chunks
    if time.monotonic() < _embedding_retry_after:
        return chunks

    from rag_app.embedder import embed

    try:
        vectors = embed([chunk["text"] for chunk in chunks])
        if len(vectors) != len(chunks):
            raise ValueError("Embedding API 返回的向量数量与输入数量不一致")
        result = [
            {**chunk, "embedding": vector}
            for chunk, vector in zip(chunks, vectors)
        ]
        if not _has_valid_embeddings(result):
            raise ValueError("Embedding API 返回了无效或维度不一致的向量")
    except Exception as error:
        _embedding_retry_after = time.monotonic() + _EMBEDDING_RETRY_SECONDS
        logger.warning("embedding 不可用，使用关键词检索：%s", error)
        return chunks

    _embedding_retry_after = 0.0
    return result


def _atomic_write_json(file_path: Path, value: object) -> None:
    """在同一目录写临时文件，再原子替换目标文件。"""
    PROCESSED_DIR.mkdir(parents=True, exist_ok=True)
    temp_path = None
    try:
        with tempfile.NamedTemporaryFile(
            mode="w",
            encoding="utf-8",
            dir=PROCESSED_DIR,
            prefix=f".{file_path.name}.",
            suffix=".tmp",
            delete=False,
        ) as temp_file:
            temp_path = Path(temp_file.name)
            json.dump(value, temp_file, ensure_ascii=False, indent=2, allow_nan=False)
            temp_file.flush()
            os.fsync(temp_file.fileno())
        os.replace(temp_path, file_path)
    finally:
        if temp_path is not None and temp_path.exists():
            temp_path.unlink()


@contextmanager
def _cache_lock():
    """使用操作系统文件锁串行化跨进程缓存写入。"""
    PROCESSED_DIR.mkdir(parents=True, exist_ok=True)
    deadline = time.monotonic() + _LOCK_TIMEOUT_SECONDS
    descriptor = os.open(_LOCK_FILE, os.O_CREAT | os.O_RDWR)

    if os.fstat(descriptor).st_size == 0:
        os.write(descriptor, b"0")
        os.fsync(descriptor)

    acquired = False
    while not acquired:
        os.lseek(descriptor, 0, os.SEEK_SET)
        try:
            if os.name == "nt":
                import msvcrt

                msvcrt.locking(descriptor, msvcrt.LK_NBLCK, 1)
            else:
                import fcntl

                fcntl.flock(descriptor, fcntl.LOCK_EX | fcntl.LOCK_NB)
            acquired = True
        except OSError:
            if time.monotonic() >= deadline:
                os.close(descriptor)
                raise TimeoutError("等待缓存锁超时")
            time.sleep(0.05)

    try:
        yield
    finally:
        try:
            os.lseek(descriptor, 0, os.SEEK_SET)
            if os.name == "nt":
                import msvcrt

                msvcrt.locking(descriptor, msvcrt.LK_UNLCK, 1)
            else:
                import fcntl

                fcntl.flock(descriptor, fcntl.LOCK_UN)
        finally:
            os.close(descriptor)


def _save_cache(chunks: list[dict], cache_key: dict) -> list[dict]:
    chunks_with_embeddings = _build_embeddings(chunks)
    _atomic_write_json(_CACHE_FILE, chunks_with_embeddings)
    _atomic_write_json(_META_FILE, cache_key)
    return chunks_with_embeddings


def _load_cache(cache_key: dict | None = None) -> list[dict] | None:
    if not _is_cache_fresh(cache_key):
        return None
    try:
        chunks = json.loads(_CACHE_FILE.read_text(encoding="utf-8"))
    except (json.JSONDecodeError, OSError):
        return None
    return chunks if _has_valid_chunk_schema(chunks) else None


def _build_stable_chunks() -> tuple[list[dict], dict]:
    """从未在读取期间变化的源文件快照构建 chunks。"""
    for _ in range(3):
        try:
            before = _cache_key()
            chunks = split_documents(
                load_documents(str(RAW_DIR)),
                chunk_size=DEFAULT_CHUNK_SIZE,
                overlap=DEFAULT_CHUNK_OVERLAP,
            )
            after = _cache_key()
        except (FileNotFoundError, PermissionError):
            time.sleep(0.01)
            continue
        if before == after:
            return chunks, after
    raise RuntimeError("源文档在缓存构建期间持续变化，请稍后重试")


def get_chunks(force_rebuild: bool = False) -> list[dict]:
    """获取最新切块；缓存失效时在跨进程锁内重建。"""
    if not force_rebuild:
        cached = _load_cache()
        if cached is not None:
            return cached

    with _cache_lock():
        if not force_rebuild:
            cache_key = _cache_key()
            cached = _load_cache(cache_key)
            if cached is not None:
                return cached

        chunks, cache_key = _build_stable_chunks()
        return _save_cache(chunks, cache_key)


def ensure_embeddings(chunks: list[dict]) -> list[dict]:
    """显式启用远程 embedding 时，为旧缓存补算向量。"""
    if not ENABLE_REMOTE_EMBEDDINGS or _has_valid_embeddings(chunks):
        return chunks

    with _cache_lock():
        cache_key = _cache_key()
        cached = _load_cache(cache_key)
        if cached is None:
            cached, cache_key = _build_stable_chunks()
        elif _has_valid_embeddings(cached):
            return cached

        result = _build_embeddings(cached)
        if _has_valid_embeddings(result):
            _atomic_write_json(_CACHE_FILE, result)
            _atomic_write_json(_META_FILE, cache_key)
        return result
