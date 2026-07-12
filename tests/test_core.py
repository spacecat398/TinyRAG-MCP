import contextlib
import io
import json
import multiprocessing
import os
import tempfile
import unittest
from pathlib import Path
from unittest.mock import Mock, patch

from rag_app import cache, embedder
from rag_app.retriever import _cosine_similarity, retrieve_keyword
from scripts import eval as eval_script


def _cache_lock_worker(processed_dir, entered, release, crash=False):
    processed_path = Path(processed_dir)
    with (
        patch.object(cache, "PROCESSED_DIR", processed_path),
        patch.object(cache, "_LOCK_FILE", processed_path / ".cache.lock"),
        patch.object(cache, "_LOCK_TIMEOUT_SECONDS", 5.0),
    ):
        with cache._cache_lock():
            entered.set()
            if crash:
                os._exit(0)
            release.wait(5)


class EmbedderTests(unittest.TestCase):
    def test_remote_embedding_requires_explicit_opt_in(self):
        with (
            patch.object(embedder, "ENABLE_REMOTE_EMBEDDINGS", False),
            patch.object(embedder.httpx, "post") as post,
        ):
            with self.assertRaisesRegex(ValueError, "未启用"):
                embedder.embed(["private text"])
            post.assert_not_called()

    def test_partial_embedding_response_is_rejected(self):
        response = Mock(status_code=200)
        response.json.return_value = {
            "data": [{"index": 0, "embedding": [1.0, 0.0]}]
        }
        with (
            patch.object(embedder, "ENABLE_REMOTE_EMBEDDINGS", True),
            patch.object(embedder, "EMBEDDING_API_KEY", "test-key"),
            patch.object(embedder.httpx, "post", return_value=response),
        ):
            with self.assertRaisesRegex(ValueError, "数量"):
                embedder.embed(["first", "second"])

    def test_inconsistent_vector_dimensions_are_rejected(self):
        response = Mock(status_code=200)
        response.json.return_value = {
            "data": [
                {"index": 0, "embedding": [1.0]},
                {"index": 1, "embedding": [1.0, 2.0]},
            ]
        }
        with (
            patch.object(embedder, "ENABLE_REMOTE_EMBEDDINGS", True),
            patch.object(embedder, "EMBEDDING_API_KEY", "test-key"),
            patch.object(embedder.httpx, "post", return_value=response),
        ):
            with self.assertRaisesRegex(ValueError, "维度"):
                embedder.embed(["first", "second"])

    def test_non_finite_vector_values_are_rejected(self):
        for invalid in (float("nan"), float("inf"), float("-inf")):
            response = Mock(status_code=200)
            response.json.return_value = {
                "data": [{"index": 0, "embedding": [invalid, 1.0]}]
            }
            with (
                self.subTest(value=invalid),
                patch.object(embedder, "ENABLE_REMOTE_EMBEDDINGS", True),
                patch.object(embedder, "EMBEDDING_API_KEY", "test-key"),
                patch.object(embedder.httpx, "post", return_value=response),
            ):
                with self.assertRaisesRegex(ValueError, "无效向量"):
                    embedder.embed(["first"])


class RetrieverTests(unittest.TestCase):
    def test_top_k_must_be_within_bounds(self):
        chunks = [{"source": "a", "chunk_id": 1, "text": "alpha"}]
        for invalid in (-1, 0, 21, True, 1.5):
            with self.subTest(top_k=invalid):
                with self.assertRaises(ValueError):
                    retrieve_keyword("alpha", chunks, top_k=invalid)

    def test_cosine_similarity_rejects_dimension_mismatch(self):
        with self.assertRaisesRegex(ValueError, "维度"):
            _cosine_similarity([1.0, 2.0], [1.0])

    def test_cosine_similarity_rejects_non_finite_values(self):
        with self.assertRaisesRegex(ValueError, "无效数值"):
            _cosine_similarity([float("nan"), 1.0], [1.0, 1.0])

    def test_cosine_similarity_avoids_overflow_for_large_finite_values(self):
        score = _cosine_similarity([1e308, 1e308], [1e308, 1e308])
        self.assertTrue(0.999 <= score <= 1.0)


class CacheTests(unittest.TestCase):
    def setUp(self):
        cache._embedding_retry_after = 0.0

    def test_partial_vectors_never_drop_chunks_or_write_stdout(self):
        chunks = [{"text": "first"}, {"text": "second"}]
        stdout = io.StringIO()
        with (
            patch.object(cache, "ENABLE_REMOTE_EMBEDDINGS", True),
            patch("rag_app.embedder.embed", return_value=[[1.0]]),
            self.assertLogs(cache.logger, level="WARNING"),
            contextlib.redirect_stdout(stdout),
        ):
            result = cache._build_embeddings(chunks)

        self.assertEqual(result, chunks)
        self.assertEqual(len(result), 2)
        self.assertEqual(stdout.getvalue(), "")

    def test_embedding_failure_enters_backoff(self):
        chunks = [{"text": "first"}]
        with (
            patch.object(cache, "ENABLE_REMOTE_EMBEDDINGS", True),
            patch("rag_app.embedder.embed", side_effect=TimeoutError("offline")) as call,
            self.assertLogs(cache.logger, level="WARNING"),
        ):
            cache._build_embeddings(chunks)
            cache._build_embeddings(chunks)
        self.assertEqual(call.call_count, 1)

    def test_content_hash_invalidates_cache_even_when_mtime_is_preserved(self):
        with tempfile.TemporaryDirectory() as temp_dir:
            root = Path(temp_dir)
            raw_dir = root / "raw"
            processed_dir = root / "processed"
            raw_dir.mkdir()
            source = raw_dir / "doc.txt"
            source.write_text("first content", encoding="utf-8")

            with self._cache_paths(raw_dir, processed_dir):
                first = cache.get_chunks()
                original_times = source.stat()
                source.write_text("other content", encoding="utf-8")
                os.utime(
                    source,
                    ns=(original_times.st_atime_ns, original_times.st_mtime_ns),
                )
                second = cache.get_chunks()

            self.assertEqual(first[0]["text"], "first content")
            self.assertEqual(second[0]["text"], "other content")

    def test_atomic_json_write_produces_complete_file(self):
        with tempfile.TemporaryDirectory() as temp_dir:
            processed_dir = Path(temp_dir)
            target = processed_dir / "cache.json"
            with patch.object(cache, "PROCESSED_DIR", processed_dir):
                cache._atomic_write_json(target, {"items": [1, 2, 3]})
            self.assertEqual(json.loads(target.read_text(encoding="utf-8")), {"items": [1, 2, 3]})

    def test_atomic_json_write_rejects_non_finite_values(self):
        with tempfile.TemporaryDirectory() as temp_dir:
            processed_dir = Path(temp_dir)
            target = processed_dir / "cache.json"
            with patch.object(cache, "PROCESSED_DIR", processed_dir):
                with self.assertRaises(ValueError):
                    cache._atomic_write_json(target, {"value": float("nan")})
            self.assertFalse(target.exists())
            self.assertEqual(list(processed_dir.glob("*.tmp")), [])

    def test_source_change_during_build_retries_with_current_content(self):
        with tempfile.TemporaryDirectory() as temp_dir:
            root = Path(temp_dir)
            raw_dir = root / "raw"
            processed_dir = root / "processed"
            raw_dir.mkdir()
            source = raw_dir / "doc.txt"
            source.write_text("version A", encoding="utf-8")
            original_load = cache.load_documents
            changed = False

            def load_then_change(raw_path):
                nonlocal changed
                documents = original_load(raw_path)
                if not changed:
                    source.write_text("version B", encoding="utf-8")
                    changed = True
                return documents

            with (
                self._cache_paths(raw_dir, processed_dir),
                patch.object(cache, "load_documents", side_effect=load_then_change),
            ):
                rebuilt = cache.get_chunks(force_rebuild=True)
                cached = cache.get_chunks()

            self.assertEqual(rebuilt[0]["text"], "version B")
            self.assertEqual(cached[0]["text"], "version B")

    def test_stable_build_retries_transient_missing_source(self):
        with tempfile.TemporaryDirectory() as temp_dir:
            root = Path(temp_dir)
            raw_dir = root / "raw"
            processed_dir = root / "processed"
            raw_dir.mkdir()
            (raw_dir / "doc.txt").write_text("current content", encoding="utf-8")
            original_cache_key = cache._cache_key
            calls = 0

            def flaky_cache_key():
                nonlocal calls
                calls += 1
                if calls == 1:
                    raise FileNotFoundError("source replaced")
                return original_cache_key()

            with (
                self._cache_paths(raw_dir, processed_dir),
                patch.object(cache, "_cache_key", side_effect=flaky_cache_key),
            ):
                rebuilt = cache.get_chunks(force_rebuild=True)

            self.assertEqual(rebuilt[0]["text"], "current content")
            self.assertGreaterEqual(calls, 3)

    def test_stable_build_retries_transient_source_permission_error(self):
        with tempfile.TemporaryDirectory() as temp_dir:
            root = Path(temp_dir)
            raw_dir = root / "raw"
            processed_dir = root / "processed"
            raw_dir.mkdir()
            (raw_dir / "doc.txt").write_text("current content", encoding="utf-8")
            original_load = cache.load_documents
            calls = 0

            def flaky_load(raw_path):
                nonlocal calls
                calls += 1
                if calls == 1:
                    raise PermissionError("source is being replaced")
                return original_load(raw_path)

            with (
                self._cache_paths(raw_dir, processed_dir),
                patch.object(cache, "load_documents", side_effect=flaky_load),
            ):
                rebuilt = cache.get_chunks(force_rebuild=True)

            self.assertEqual(rebuilt[0]["text"], "current content")
            self.assertEqual(calls, 2)

    def test_malformed_chunk_cache_is_rebuilt(self):
        with tempfile.TemporaryDirectory() as temp_dir:
            root = Path(temp_dir)
            raw_dir = root / "raw"
            processed_dir = root / "processed"
            raw_dir.mkdir()
            processed_dir.mkdir()
            (raw_dir / "doc.txt").write_text("current content", encoding="utf-8")

            with self._cache_paths(raw_dir, processed_dir):
                cache._CACHE_FILE.write_text('[{"text": "broken"}]', encoding="utf-8")
                cache._META_FILE.write_text(
                    json.dumps(cache._cache_key()),
                    encoding="utf-8",
                )
                rebuilt = cache.get_chunks()

            self.assertEqual(rebuilt[0]["source"], "doc.txt")
            self.assertEqual(rebuilt[0]["text"], "current content")

    def test_ensure_embeddings_rebuilds_stale_input_from_current_sources(self):
        with tempfile.TemporaryDirectory() as temp_dir:
            root = Path(temp_dir)
            raw_dir = root / "raw"
            processed_dir = root / "processed"
            raw_dir.mkdir()
            (raw_dir / "doc.txt").write_text("current content", encoding="utf-8")
            stale = [{"source": "doc.txt", "chunk_id": 1, "text": "stale content"}]

            def add_embeddings(chunks):
                return [{**chunk, "embedding": [1.0]} for chunk in chunks]

            with (
                self._cache_paths(raw_dir, processed_dir),
                patch.object(cache, "ENABLE_REMOTE_EMBEDDINGS", True),
                patch.object(cache, "_build_embeddings", side_effect=add_embeddings),
            ):
                result = cache.ensure_embeddings(stale)

            self.assertEqual(result[0]["text"], "current content")

    def test_cache_lock_serializes_cross_process_contenders(self):
        with tempfile.TemporaryDirectory() as temp_dir:
            processed_dir = Path(temp_dir)
            context = multiprocessing.get_context("spawn")
            first_entered = context.Event()
            release_first = context.Event()
            second_entered = context.Event()
            release_second = context.Event()
            first = context.Process(
                target=_cache_lock_worker,
                args=(str(processed_dir), first_entered, release_first),
            )
            second = context.Process(
                target=_cache_lock_worker,
                args=(str(processed_dir), second_entered, release_second),
            )

            try:
                first.start()
                self.assertTrue(first_entered.wait(3))
                second.start()
                self.assertFalse(second_entered.wait(0.2))
                release_first.set()
                self.assertTrue(second_entered.wait(3))
                release_second.set()
                first.join(3)
                second.join(3)
                self.assertEqual(first.exitcode, 0)
                self.assertEqual(second.exitcode, 0)
            finally:
                release_first.set()
                release_second.set()
                if first.is_alive():
                    first.terminate()
                if second.is_alive():
                    second.terminate()

    def test_cache_lock_is_released_when_owner_process_exits(self):
        with tempfile.TemporaryDirectory() as temp_dir:
            context = multiprocessing.get_context("spawn")
            owner_entered = context.Event()
            unused_release = context.Event()
            next_entered = context.Event()
            release_next = context.Event()
            owner = context.Process(
                target=_cache_lock_worker,
                args=(temp_dir, owner_entered, unused_release, True),
            )
            next_owner = context.Process(
                target=_cache_lock_worker,
                args=(temp_dir, next_entered, release_next),
            )

            try:
                owner.start()
                self.assertTrue(owner_entered.wait(3))
                owner.join(3)
                self.assertEqual(owner.exitcode, 0)
                next_owner.start()
                self.assertTrue(next_entered.wait(3))
                release_next.set()
                next_owner.join(3)
                self.assertEqual(next_owner.exitcode, 0)
            finally:
                release_next.set()
                if owner.is_alive():
                    owner.terminate()
                if next_owner.is_alive():
                    next_owner.terminate()

    def test_embedding_model_and_endpoint_change_cache_key(self):
        with (
            patch.object(cache, "ENABLE_REMOTE_EMBEDDINGS", True),
            patch.object(cache, "_raw_file_info", return_value={}),
            patch.object(cache, "EMBEDDING_MODEL", "model-a"),
            patch.object(cache, "EMBEDDING_BASE_URL", "https://first.example/v1"),
        ):
            first = cache._cache_key()
        with (
            patch.object(cache, "ENABLE_REMOTE_EMBEDDINGS", True),
            patch.object(cache, "_raw_file_info", return_value={}),
            patch.object(cache, "EMBEDDING_MODEL", "model-b"),
            patch.object(cache, "EMBEDDING_BASE_URL", "https://second.example/v1"),
        ):
            second = cache._cache_key()

        self.assertNotEqual(first, second)
        self.assertNotIn("https://first.example/v1", json.dumps(first))

    @staticmethod
    @contextlib.contextmanager
    def _cache_paths(raw_dir: Path, processed_dir: Path):
        with contextlib.ExitStack() as stack:
            stack.enter_context(patch.object(cache, "RAW_DIR", raw_dir))
            stack.enter_context(patch.object(cache, "PROCESSED_DIR", processed_dir))
            stack.enter_context(
                patch.object(cache, "_CACHE_FILE", processed_dir / "chunks.json")
            )
            stack.enter_context(patch.object(cache, "_META_FILE", processed_dir / "meta.json"))
            stack.enter_context(
                patch.object(cache, "_LOCK_FILE", processed_dir / ".cache.lock")
            )
            stack.enter_context(patch.object(cache, "ENABLE_REMOTE_EMBEDDINGS", False))
            yield


class EvalTests(unittest.TestCase):
    def test_eval_returns_failure_count(self):
        cases = [{"question": "anything", "expected_keywords": ["missing"]}]
        with (
            patch.object(eval_script, "TEST_CASES", cases),
            patch.object(eval_script, "_answer_eval_question", return_value="answer"),
            contextlib.redirect_stdout(io.StringIO()),
        ):
            self.assertEqual(eval_script.run_eval(), 1)


if __name__ == "__main__":
    unittest.main()
