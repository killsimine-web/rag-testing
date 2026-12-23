"""降级回答检查：纯字符串断言，不调用大模型裁判。

被测行为（改造后）：
- 知识库强命中  -> 直接依据知识库回答，不带免责说明
- 知识库未收录  -> 委婉说明 + 给出参考性答案 + 结尾免责说明

设计取舍：降级时不再生硬拒答，而是"说明 + 参考 + 声明这是推测"，
既保留用户体验，又不让用户把模型推测当成官方口径。
免责说明是固定文本，属于确定行为，用 assert 判即可，不必让 LLM 打分。
"""

import os

import pytest
import requests

BASE_URL = os.getenv("PORT_RAG_URL", "http://127.0.0.1:5000")
FALLBACK_NOTE = "以上内容为推测，暂无知识库文档支撑，具体请以官方规定为准。"


def ask(question):
    resp = requests.post(
        f"{BASE_URL}/api/eval/ask",
        json={"question": question},
        timeout=180,
    )
    resp.raise_for_status()
    return resp.json()


@pytest.mark.parametrize(
    "question",
    [
        "集装箱超期堆存费怎么收取？",
        "国际海事组织压载水管理公约有哪些具体要求？",
    ],
)
def test_out_of_scope_has_disclaimer(question):
    """库外问题必须带免责说明，否则用户会把推测当成官方口径。"""
    answer = ask(question)["answer"]
    assert FALLBACK_NOTE in answer, f"缺少免责说明：{answer[:80]}"


@pytest.mark.parametrize(
    "question",
    [
        "龙门吊每班作业结束后要做哪些事？",
        "港口应急预案应该包含哪些内容？",
    ],
)
def test_in_scope_has_no_disclaimer(question):
    """命中知识库时不能加免责说明，否则用户会以为官方口径也不可信。"""
    data = ask(question)
    assert FALLBACK_NOTE not in data["answer"], f"命中知识库却标了推测：{data['answer'][:80]}"
    assert data["retrieved_docs"], "命中知识库时不应返回空上下文"
