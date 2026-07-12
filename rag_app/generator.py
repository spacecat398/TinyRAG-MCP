"""生成器：根据检索到的参考片段生成答案。

当前版本不调用大模型，只做一个简单的规则式回答。
后续可以替换成 Ollama、OpenAI、Claude 或其他 LLM。
"""

import re


_MIN_RELEVANCE_SCORE = 0.3


def generate_answer(query: str, retrieved_chunks: list[dict]) -> str:
    """根据检索片段生成答案。"""
    if not retrieved_chunks:
        return "知识库中没有找到相关内容。"

    # embedding 检索分数低于阈值时视为不相关
    top_score = retrieved_chunks[0].get("score", 1.0)
    if top_score < _MIN_RELEVANCE_SCORE:
        return "知识库中没有找到相关内容。"

    context = "\n".join(chunk["text"] for chunk in retrieved_chunks)

    # 针对“小明的宠物叫什么？”这类问题做一个简单规则抽取。
    pet_patterns = [
        r"小明有一只宠物狗，名字叫([^。\n]+)",
        r"小明的宠物叫([^。\n]+)",
        r"宠物狗，名字叫([^。\n]+)",
        r"名字叫([^。\n]+)",
    ]

    if "小明" in query and "宠物" in query:
        for pattern in pet_patterns:
            match = re.search(pattern, context)
            if match:
                pet_name = match.group(1).strip()
                return f"根据知识库，小明有一只宠物狗，名字叫{pet_name}。"

    # 默认回答：返回最相关片段的前一小段内容。
    best_chunk = retrieved_chunks[0]["text"]
    short_text = best_chunk[:200].strip()

    return f"根据知识库，{short_text}"
