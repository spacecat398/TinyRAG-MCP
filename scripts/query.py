"""命令行查询入口。"""

import sys
from pathlib import Path

# 把项目根目录加入 Python 模块搜索路径
PROJECT_ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(PROJECT_ROOT))

from rag_app.pipeline import answer_question


def main() -> None:
    # 优先使用命令行参数；无参数时回退到交互式输入
    if len(sys.argv) > 1:
        query = " ".join(sys.argv[1:]).strip()
    else:
        query = input("请输入问题：").strip()

    if not query:
        print("问题不能为空。")
        return

    answer, retrieved_chunks = answer_question(query)

    print("\n答案：")
    print(answer)

    print("\n参考片段：")
    for index, chunk in enumerate(retrieved_chunks, start=1):
        source = chunk["source"]
        chunk_id = chunk["chunk_id"]
        score = chunk["score"]
        text = chunk["text"]

        print(f"[{index}] 来源：{source}，chunk：{chunk_id}，score：{score}")
        print(text)
        print()


if __name__ == "__main__":
    main()
