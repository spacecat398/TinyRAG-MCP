# Changelog

## 0.3.1 - 2026-07-13

### Added

- Licensed TinyRAG under the MIT License.
- Added license metadata and an MIT badge to the project documentation.

No runtime behavior changed in this release.

## 0.3.0 - 2026-07-12

TinyRAG 0.3.0 focuses on privacy, cache consistency, and MCP runtime reliability.

### Important Change

Remote embeddings are now disabled by default. Setting `OPENAI_API_KEY` alone no longer sends documents or queries to a remote endpoint.

To enable semantic retrieval explicitly:

```ini
TINYRAG_ENABLE_REMOTE_EMBEDDINGS=true
OPENAI_API_KEY=your-key
OPENAI_BASE_URL=https://api.openai.com/v1
EMBEDDING_MODEL=text-embedding-3-small
```

### Security and Privacy

- Require explicit consent before using a remote Embedding API.
- Keep MCP protocol output clean by sending diagnostics to stderr instead of stdout.
- Reject incomplete, duplicated, malformed, non-finite, or dimensionally inconsistent embedding responses.
- Limit `top_k` to integers from 1 through 20.

### Reliability

- Detect document changes with content hashes instead of modification time alone.
- Bind cached chunks and metadata to the same stable source snapshot.
- Refresh MCP results when source documents change during runtime.
- Serialize cache rebuilds with operating-system file locks.
- Release cache locks automatically when an owner process exits.
- Write cache files atomically and clean up failed temporary writes.
- Back off after remote embedding failures and continue with keyword retrieval.
- Rebuild malformed cache data instead of using invalid chunk structures.

### Validation

- Added 22 unit tests for privacy, embedding validation, cache consistency, locking, numeric stability, and evaluation failures.
- Isolated the built-in evaluation from user documents.
- Return a non-zero process exit code when evaluation fails.
- Verified 3/3 built-in evaluation cases, Python compilation, endpoint queries, and clean MCP imports.

Full technical details are available in `REVIEW_FIX_REPORT.md`.
