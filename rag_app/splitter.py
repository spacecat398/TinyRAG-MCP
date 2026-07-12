"""文本切块器：把长文档切成较小的 chunk。"""


def split_text(text: str, chunk_size: int = 500, overlap: int = 80) -> list[str]:
    """把单篇文本切成多个字符串 chunk。"""
    if chunk_size <= 0:
        raise ValueError("chunk_size 必须大于 0")

    if overlap < 0:
        raise ValueError("overlap 不能小于 0")

    if overlap >= chunk_size:
        raise ValueError("overlap 必须小于 chunk_size")

    chunks = []
    start = 0

    while start < len(text):
        end = start + chunk_size
        chunk = text[start:end].strip()

        if chunk:
            chunks.append(chunk)

        start = end - overlap

    return chunks


def split_documents(
    documents: list[dict],
    chunk_size: int = 500,
    overlap: int = 80,
) -> list[dict]:
    """把多篇文档切块，并保留来源文件名。

    输入：
    [
        {
            "source": "a.txt",
            "text": "..."
        }
    ]

    输出：
    [
        {
            "source": "a.txt",
            "text": "...",
            "chunk_id": 1
        }
    ]
    """
    all_chunks = []

    for document in documents:
        source = document["source"]
        text = document["text"]

        text_chunks = split_text(
            text=text,
            chunk_size=chunk_size,
            overlap=overlap,
        )

        for index, chunk_text in enumerate(text_chunks, start=1):
            all_chunks.append(
                {
                    "source": source,
                    "chunk_id": index,
                    "text": chunk_text,
                }
            )

    return all_chunks
