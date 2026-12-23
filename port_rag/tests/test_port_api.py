"""港口问答系统接口测试：鉴权、参数校验、越权、错误格式一致性。

断言原则：
    1. 断言"契约"，不断言"实现"——比如断言 Content-Type 是 JSON，不断言具体文案
    2. 一个用例只验证一个契约点，失败时能直接看出是哪条规则被破坏
    3. 异常路径优先，正常路径交给效果测试（RAGAS）覆盖

所有用例都不触发 AI 调用（成功路径会调），所以整批跑完只要几秒。
"""

import pytest

from conftest import BASE_URL


def _json(resp):
    """安全解析 JSON，失败返回 None，避免用例因解析异常而掩盖真正的断言问题。"""
    try:
        return resp.json()
    except ValueError:
        return None


# ---------- 第一类：鉴权 ----------

def test_unauthenticated_chat_send_returns_401_json(anon, session_id):
    """未登录调用业务接口应返回 401 + JSON，而不是跳转登录页。

    期望：401，Content-Type 含 application/json
    现实：Flask 的 @login_required 会 redirect 到 /login（302 + HTML）
    影响：前端 fetch 会静默跟随跳转，拿到一段 HTML 当 JSON 解析，报莫名其妙的错
    """
    resp = anon.post(
        f"{BASE_URL}/api/chat/send",
        json={"session_id": session_id, "message": "测试"},
        timeout=10,
        allow_redirects=False,
    )
    assert resp.status_code == 401, f"未登录访问返回了 {resp.status_code}，应为 401"
    assert "application/json" in resp.headers.get("Content-Type", ""), \
        f"响应不是 JSON：{resp.headers.get('Content-Type')}"


def test_eval_endpoint_requires_auth(anon):
    """评测接口会消耗 AI 额度，必须鉴权。

    该接口当前没有 @login_required，任何人都能匿名调用刷额度。
    """
    resp = anon.post(f"{BASE_URL}/api/eval/ask", json={"question": "测试"}, timeout=60)
    assert resp.status_code in (401, 403), f"匿名调用返回 {resp.status_code}，应被拒绝"


# ---------- 第二类：参数校验 ----------

@pytest.mark.parametrize(
    "payload,desc",
    [
        ({}, "完全缺参数"),
        ({"session_id": None, "message": "你好"}, "session_id 为 null"),
        ({"session_id": 1, "message": "   "}, "message 全是空白"),
        ({"session_id": 1}, "缺 message 字段"),
    ],
)
def test_chat_send_rejects_bad_params(user_a, payload, desc):
    """参数缺失/为空时应返回 400 + JSON 错误体。"""
    s, _ = user_a
    resp = s.post(f"{BASE_URL}/api/chat/send", json=payload, timeout=10)
    assert resp.status_code == 400, f"{desc}：返回 {resp.status_code}，应为 400"
    body = _json(resp)
    assert body is not None and "error" in body, f"{desc}：错误响应体不是 JSON：{resp.text[:120]}"


def test_chat_send_rejects_non_json_body(user_a):
    """Content-Type 不是 JSON 时应被拒绝，且错误体必须是 JSON。

    修前：直接调 request.get_json() 抛 415 + HTML 页面，与业务错误格式不一致。
    修后：统一错误处理器把 /api/ 下的 4xx 都渲染成 {"error": ...}。
    注意这里接受 400 或 415：415 Unsupported Media Type 是语义更准确的标准化码，
    断言不该锁死具体码值，只锁"被拒绝 + 是 JSON"这个契约。
    """
    s, _ = user_a
    resp = s.post(
        f"{BASE_URL}/api/chat/send",
        data="session_id=1&message=hello",
        headers={"Content-Type": "application/x-www-form-urlencoded"},
        timeout=10,
    )
    assert resp.status_code in (400, 415), f"非 JSON 请求返回 {resp.status_code}，应被拒绝"
    assert _json(resp) is not None, f"错误响应不是 JSON：{resp.text[:120]}"


def test_chat_send_rejects_overlong_message(user_a, session_id):
    """超长 message 应在入口被拦截，而不是透传到模型再失败。

    当前没有长度上限，超长文本会直接进 LLM，可能触发 token 超限。
    """
    s, _ = user_a
    resp = s.post(
        f"{BASE_URL}/api/chat/send",
        json={"session_id": session_id, "message": "港口" * 6000},
        timeout=120,
    )
    assert resp.status_code in (400, 413), f"超长消息返回 {resp.status_code}，应被拒绝"


# ---------- 第三类：越权与资源归属 ----------

def test_user_cannot_read_others_session(user_b, session_id):
    """B 不能读 A 的会话历史。"""
    s, _ = user_b
    resp = s.get(f"{BASE_URL}/api/chat/history/{session_id}", timeout=10)
    assert resp.status_code == 404, f"越权读取返回 {resp.status_code}，应为 404"


def test_user_cannot_delete_others_session(user_b, session_id):
    """B 不能删 A 的会话。"""
    s, _ = user_b
    resp = s.post(f"{BASE_URL}/api/chat/delete/{session_id}", timeout=10)
    assert resp.status_code == 404, f"越权删除返回 {resp.status_code}，应为 404"


def test_nonexistent_session_returns_404(user_a):
    """不存在的会话应返回 404 而不是 500。"""
    s, _ = user_a
    resp = s.get(f"{BASE_URL}/api/chat/history/99999999", timeout=10)
    assert resp.status_code == 404, f"返回 {resp.status_code}，应为 404"


# ---------- 第四类：状态码与语义 ----------

def test_ai_failure_should_not_return_200(user_a, monkeypatch):
    """AI 调用失败时不应返回 200。

    当前实现把异常吞成提示文案塞进 response 字段，HTTP 仍是 200，
    上游无法区分"成功"与"降级失败"，监控也统计不到错误率。
    这里通过传入必然超限的输入间接复现"AI 失败但 200"的场景。
    """
    s, _ = user_a
    resp = s.post(
        f"{BASE_URL}/api/chat/send",
        json={"session_id": 1, "message": "测试" * 10000},
        timeout=120,
    )
    if resp.status_code == 200:
        body = _json(resp) or {}
        text = body.get("response", "")
        pytest.fail(
            "AI 失败仍返回 200："
            f"{text[:80]}。业务失败应映射为非 2xx，或至少在响应体里给出 error 字段"
        )
