"""自动评估脚本：用内置测试用例验证 RAG 流程是否正常。

用法：uv run python scripts/eval.py
"""
import sys
from pathlib import Path

# 把项目根目录加入 Python 模块搜索路径
PROJECT_ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(PROJECT_ROOT))

from rag_app.generator import generate_answer
from rag_app.retriever import retrieve_keyword
from rag_app.splitter import split_documents


# 内置测试用例
# 通过条件：
# - 普通用例：生成答案必须包含 expected_keywords 中的所有关键词
# - 负样本（negative: true）：生成答案必须返回"未找到"信息
TEST_CASES = [
    {
        "question": "小明的宠物叫什么？",
        "expected_keywords": ["旺财"],
    },
    {
        "question": "RAG 是什么？",
        "expected_keywords": ["检索", "生成"],
    },
    {
        "question": "abc xyz",
        "negative": True,
    },
]

EVAL_DOCUMENTS = [
    {
        "source": "eval-rag.txt",
        "text": (
            "RAG（检索增强生成）是一种结合信息检索和文本生成的技术。"
            "系统先检索相关知识片段，再根据这些内容生成答案。"
        ),
    },
    {
        "source": "eval-pet.txt",
        "text": "小明有一只宠物狗，名字叫旺财。",
    },
]
EVAL_CHUNKS = split_documents(EVAL_DOCUMENTS)


def check_answer(answer: str, expected_keywords: list) -> tuple:
    """判断 answer 是否包含全部 expected_keywords。

    Returns:
        (是否通过, 缺少的关键词列表)
    """
    missing = [kw for kw in expected_keywords if kw not in answer]
    return (len(missing) == 0, missing)


def _answer_eval_question(question: str) -> str:
    retrieved = retrieve_keyword(question, EVAL_CHUNKS)
    return generate_answer(question, retrieved)


def run_eval() -> int:
    """跑一遍隔离测试用例，返回失败数量。"""
    passed = 0
    failed = 0

    for case in TEST_CASES:
        question = case["question"]

        answer = _answer_eval_question(question)

        if case.get("negative"):
            ok = "没有找到相关内容" in answer
            if ok:
                print(f"[PASS] [负样本] {question}")
                print(f"答案：{answer}")
                passed += 1
            else:
                print(f"[FAIL] [负样本] {question}")
                print(f"答案：{answer}（应返回'没有找到相关内容'）")
                failed += 1
            print()
            continue

        expected = case["expected_keywords"]
        ok, missing = check_answer(answer, expected)

        if ok:
            print(f"[PASS] {question}")
            print(f"答案：{answer}")
            passed += 1
        else:
            print(f"[FAIL] {question}")
            print(f"答案：{answer}")
            print(f"缺少关键词：{missing}")
            failed += 1
        print()

    total = passed + failed
    print(f"总计：{total}，通过：{passed}，失败：{failed}")
    return failed


if __name__ == "__main__":
    raise SystemExit(1 if run_eval() else 0)
