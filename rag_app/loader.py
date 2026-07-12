"""文档加载器：读取 data/raw 目录下的 txt 文档。"""

from pathlib import Path


def load_documents(raw_dir: str = "data/raw") -> list[dict]:
    """加载 raw_dir 下所有 .txt 文件。

    返回格式：
    [
        {
            "source": "文件名.txt",
            "text": "文件内容"
        }
    ]
    """
    documents = []
    raw_path = Path(raw_dir)

    if not raw_path.exists():
        raise FileNotFoundError(f"目录不存在：{raw_dir}")

    for txt_file in raw_path.glob("*.txt"):
        content = txt_file.read_text(encoding="utf-8-sig", errors="ignore")
        content = content.strip()

        if not content:
            continue

        documents.append(
            {
                "source": txt_file.name,
                "text": content,
            }
        )

    return documents
