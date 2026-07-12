# TinyRAG

Your agent already has an LLM. TinyRAG gives it a private knowledge base through MCP.

No Docker. No vector database. No mandatory API key. Put your UTF-8 text files in a folder, connect the MCP server, and let your agent handle the rest.

Give this repository to your agent and tell it:

> Install TinyRAG, add my text documents, run its evaluation, and configure it as a local stdio MCP server. Do not commit secrets or private documents.

Repository: https://github.com/spacecat398/TinyRAG-MCP

---

你的 Agent 已经拥有 LLM，TinyRAG 通过 MCP 为它提供一个私有知识库。

无需 Docker，无需向量数据库，也不强制要求 API Key。把 UTF-8 文本文档放进文件夹，连接 MCP 服务器，剩下的交给你的 Agent。

把这个仓库地址发给你的 Agent，并告诉它：

> 安装 TinyRAG，添加我的文本文档，运行项目评估，并将它配置为本地 stdio MCP 服务器。不要提交密钥或私人文档。

仓库地址：https://github.com/spacecat398/TinyRAG-MCP

---

## Agent Instructions

This section is written for AI agents that install, configure, or operate TinyRAG.

### Objective

Install TinyRAG as a local MCP server and expose the user's UTF-8 `.txt` documents as searchable knowledge. Prefer the smallest working configuration. Do not add Docker, a vector database, or an LLM dependency unless the user explicitly requests one.

### Requirements

- Python 3.12 or newer
- `uv` preferred; `pip` is supported
- Git
- A host that can launch local stdio MCP servers

### Install

```bash
git clone https://github.com/spacecat398/TinyRAG-MCP.git
cd TinyRAG-MCP
uv sync
uv run python scripts/eval.py
```

Expected evaluation result: 3 passed, 0 failed.

If `uv` is unavailable:

```bash
python -m venv .venv
python -m pip install -r requirements.txt
python scripts/eval.py
```

Activate `.venv` first when required by the operating system.

### Add Knowledge

1. Put UTF-8 `.txt` files in `data/raw/`.
2. Run a query or restart the MCP server.
3. TinyRAG automatically rebuilds `data/processed/` when source file names, modification times, or chunk settings change.

Do not commit private documents unless the user explicitly approves it. The included sample documents may be removed.

### Configure MCP

Use the following local stdio server definition. Replace `cwd` with the absolute repository path on the current machine.

```json
{
  "mcpServers": {
    "tinyrag": {
      "command": "uv",
      "args": ["run", "python", "rag_app/mcp_server.py"],
      "cwd": "/absolute/path/to/TinyRAG-MCP"
    }
  }
}
```

Windows paths may use forward slashes, for example `C:/Users/name/TinyRAG-MCP`.

Configuration file names and locations vary by MCP host. Adapt the object to the host's schema without changing the command, arguments, or working directory. TinyRAG uses stdio; do not configure it as an HTTP server.

### Available Tools

| Tool | Purpose |
|---|---|
| `query_knowledge_base(question)` | Retrieve relevant context and return a lightweight grounded answer or excerpt |
| `search_relevant_chunks(question, top_k=3)` | Return source chunks for the calling agent to reason over |
| `list_documents()` | List indexed source documents |

For agentic workflows, prefer `search_relevant_chunks` when the calling agent should produce the final answer itself.

### Retrieval Modes

TinyRAG works without an API key:

- Default: local keyword retrieval
- Optional: semantic retrieval through an OpenAI-compatible Embedding API
- Fallback: keyword retrieval when the Embedding API is unavailable

To enable semantic retrieval, create `.env` from `.env.example`:

```ini
OPENAI_API_KEY=
OPENAI_BASE_URL=https://api.openai.com/v1
EMBEDDING_MODEL=text-embedding-3-small
```

Never commit `.env`. When embeddings are enabled, document chunks and queries are sent to the configured API endpoint. Inform the user before enabling a remote endpoint for private data.

### Direct Query

```bash
uv run python scripts/query.py "What does the knowledge base say about RAG?"
```

Interactive mode:

```bash
uv run python scripts/query.py
```

### Operational Constraints

- Supported source format: `.txt` only
- Transport: local MCP stdio only
- Generation: lightweight rule/excerpt generation, not a general-purpose LLM
- Storage: JSON cache under `data/processed/`
- Default chunk size: 500 characters
- Default overlap: 80 characters
- Default retrieval count: 3 chunks

The calling agent is expected to handle general reasoning and answer generation. TinyRAG focuses on loading, caching, and retrieving local context.

### Safety Rules

- Never expose or commit `.env`.
- Never commit `.venv/` or `data/processed/`.
- Treat files in `data/raw/` as potentially private.
- Do not silently enable a remote Embedding API.
- Do not delete user documents when rebuilding the cache.
- Keep paths relative to the repository except for the MCP host's required absolute `cwd`.

### Important Files

```text
rag_app/mcp_server.py   MCP stdio entry point
rag_app/pipeline.py     retrieval pipeline
rag_app/retriever.py    keyword and embedding retrieval
rag_app/cache.py        automatic local cache
data/raw/               user source documents
data/processed/         generated cache, ignored by Git
scripts/eval.py         smoke evaluation
scripts/query.py        command-line query tool
.env.example            optional embedding configuration
```

### Completion Check

Before reporting installation complete, verify all of the following:

1. `uv run python scripts/eval.py` passes.
2. `data/raw/` contains the intended documents.
3. The MCP configuration uses an absolute and existing `cwd`.
4. The MCP host can see `query_knowledge_base`, `search_relevant_chunks`, and `list_documents`.
5. No secret or private generated file is staged in Git.
