"""性能测试：对比本地 Web 路径与 AI 问答路径的并发表现。

用法：
    # 本地页面路径（不调模型）
    python -m locust -f locustfile.py FastUser --headless -u 20 -r 20 -t 15s --only-summary --csv r_fast20

    # AI 路径（每次请求触发一次 embedding + 一次大模型调用，成本高，并发要小）
    $env:EVAL_API_TOKEN="..."    # 先设置
    python -m locust -f locustfile.py AiUser --headless -u 6 -r 3 -t 20s --only-summary --csv r_ai6

设计要点：
    1. 两组场景分开跑。混在一起会把慢请求的排队效应算到快接口头上，
       看不出"框架本身"和"模型调用"各占多少。
    2. AI 场景并发必须小。每次请求都是真实 LLM 调用，并发大不仅烧钱，
       还会把"模型响应慢"和"服务端排队"混成同一个现象，无法归因。
    3. 看 P95 / P99 而不是平均值。平均值会被大量快请求稀释，
       用户体感由尾延迟决定。
"""

import os

from locust import HttpUser, between, task

BASE_URL = os.getenv("PORT_RAG_URL", "http://127.0.0.1:5000")
EVAL_TOKEN = os.getenv("EVAL_API_TOKEN", "")


class FastUser(HttpUser):
    """本地 Web 路径：只渲染登录页，不调任何外部依赖。用来测框架基线吞吐。"""

    host = BASE_URL
    wait_time = between(0.1, 0.3)

    @task
    def login_page(self):
        self.client.get("/login", name="/login")


class AiUser(HttpUser):
    """AI 问答路径：每次请求触发一次向量检索 + 一次大模型生成。"""

    host = BASE_URL
    wait_time = between(1, 2)

    @task
    def ask(self):
        self.client.post(
            "/api/eval/ask",
            json={"question": "龙门吊每班作业结束后要做哪些事？"},
            headers={"X-Eval-Token": EVAL_TOKEN},
            name="/api/eval/ask",
            timeout=180,
        )
