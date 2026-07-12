# TinyRAG

Don't want to burden your agent with a bloated RAG stack? Try TinyRAG, an ultra-lightweight RAG solution built for personal users and AI agents.

TinyRAG 是面向 OpenClaw、Hermes 等 AI Agent 的轻量级本地知识库和 MCP 服务器。默认使用本地关键词检索；配置 OpenAI 兼容 Embedding API 后，会自动升级为语义检索。

## 前置条件

- Python >= 3.12
- [uv](https://docs.astral.sh/uv/)（推荐）或 pip

## 快速开始

### 1. 安装依赖（推荐 uv）

```bash
uv sync
```

不用 uv 时也可以使用 pip：

```bash
python -m venv .venv

# Linux / macOS
source .venv/bin/activate

# Windows PowerShell
.venv\Scripts\Activate.ps1

python -m pip install -r requirements.txt
```

### 2. 可选配置 API Key 和端点

复制环境变量模板，编辑填入你的信息：

```bash
# Linux / macOS
cp .env.example .env

# Windows PowerShell
copy .env.example .env
```

`.env` 文件内容示例：

```ini
OPENAI_API_KEY=sk-你的令牌
OPENAI_BASE_URL=https://api.openai.com/v1
EMBEDDING_MODEL=text-embedding-3-small
```

不创建 `.env` 或不填写 `OPENAI_API_KEY` 也能用，系统自动回退到关键词检索。

### 3. 验证

```bash
uv run python scripts/eval.py
```

看到 `3/3 PASS` 即正常。

### 4. 查询

```bash
# 命令行查询
uv run python scripts/query.py "小明的宠物叫什么？"

# 交互式查询
uv run python scripts/query.py
```

## 配置 MCP 服务器

MCP 服务器将知识库暴露为工具，供支持 MCP 协议的 agent 调用。

### 启动服务器

```bash
# Linux / macOS
uv run python rag_app/mcp_server.py

# Windows PowerShell 同上
uv run python rag_app/mcp_server.py
```

### 工具列表

| 工具 | 说明 |
|---|---|
| `query_knowledge_base` | 检索知识库并生成答案 |
| `list_documents` | 列出知识库中的文档 |
| `search_relevant_chunks` | 仅检索原文片段，不生成 |

### 配置到 Agent

项目目录下提供了 `prover.json` 配置示例。其他支持 MCP 的 Agent 也可以使用同样的服务器命令：

```json
{
  "mcpServers": {
    "tinyrag": {
      "command": "uv",
      "args": ["run", "python", "rag_app/mcp_server.py"]
    }
  }
}
```

### 配置到 Claude Desktop

编辑 `claude_desktop_config.json`：

```json
{
  "mcpServers": {
    "tinyrag": {
      "command": "uv",
      "args": ["run", "python", "rag_app/mcp_server.py"],
      "cwd": "你的项目绝对路径"
    }
  }
}
```

### 配置到 Cline / Roo Code 等 VS Code 扩展

在扩展的 MCP 配置中添加：

- **command**: `uv`
- **args**: `run`, `python`, `rag_app/mcp_server.py`
- **cwd**: 项目目录的绝对路径

## 项目结构

```
├── rag_app/
│   ├── cache.py        # 缓存层（切块 + 可选向量持久化）
│   ├── config.py       # 配置（路径、API 参数）
│   ├── embedder.py     # OpenAI 兼容 Embedding API 客户端
│   ├── generator.py    # 规则式生成器
│   ├── loader.py       # 文档加载器
│   ├── mcp_server.py   # MCP 服务器入口
│   ├── retriever.py    # 检索器（语义 + 关键词回退）
│   └── splitter.py     # 文本切块
├── scripts/
│   ├── eval.py         # 自动评估
│   ├── query.py        # 命令行查询
│   └── ingest.py       # 加载 + 切块（持久化占位）
├── data/raw/           # 放你的 .txt 文档
├── .env.example        # 环境变量模板
├── prover.json         # MCP 配置示例
└── pyproject.toml
```

## 添加文档

把 UTF-8 编码的 `.txt` 文件放到 `data/raw/` 下，下次查询时自动加载并建索引。生成的缓存位于 `data/processed/`，可删除后自动重建。

## 配置

所有配置通过环境变量或 `.env` 文件：

| 变量 | 说明 | 默认值 |
|---|---|---|
| `OPENAI_API_KEY` | Embedding API Key | — |
| `OPENAI_BASE_URL` | API 端点 | `https://api.openai.com/v1` |
| `EMBEDDING_MODEL` | 模型名 | `text-embedding-3-small` |

不配置 API Key 则自动回退到关键词检索。

## 跨平台说明

- 路径全部基于项目根目录自动计算，不依赖本机绝对路径。
- Windows、Linux、macOS 均使用同一套 Python 入口命令。
- `.env`、`.venv/`、`data/processed/` 不需要复制；换机器后重新安装依赖并运行即可。
