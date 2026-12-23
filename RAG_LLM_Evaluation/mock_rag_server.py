"""本地假 RAG 接口（被测对象），只用标准库，不需要额外依赖。

启动：
    python mock_rag_server.py
    python mock_rag_server.py --mode degraded     # 直接以劣化模式启动

接口：
    POST /ask   {"question": "...", "chat_history": []}
      -> {"answer": "...", "retrieved_docs": [{"page_content": "..."}, ...]}
    GET  /health

两种模式（用 query 参数临时覆盖：POST /ask?mode=degraded）：
    normal   检索返回相关文档，答案完全来自文档   -> 指标应该高
    degraded 检索返回无关文档，答案编造了数字     -> 指标应该掉下来
"""

import argparse
import json
import math
import os
import re
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer
from urllib.parse import parse_qs, urlparse

CORPUS = {
    "doc_articles": "The Selenium WebDriver Python course contains 23 articles that cover setup, locators, "
    "waits, page objects and CI integration.",
    "doc_resources": "Learners also get 15 downloadable resources, including code samples, cheat sheets "
    "and a docker compose file for running the browsers.",
    "doc_requirements": "The Python course requires no prior programming experience. You only need Python 3 "
    "installed locally and pip available on your PATH.",
    "doc_duration": "The full course runs 42 hours of video, split into 11 sections and 96 lectures.",
    "doc_certificate": "After finishing the course you receive a certificate of completion, which you can "
    "share on LinkedIn.",
    "doc_browsers": "The course examples run on Chrome, Firefox and Edge. Safari is not covered because "
    "WebDriver support for Safari is limited.",
    "doc_ci": "CI integration is demonstrated with GitHub Actions, and the same pipeline can be adapted "
    "to Jenkins or GitLab CI.",
    "doc_price": "The course is priced at 199 USD. Students get a 40 percent discount with a valid "
    "student email address.",
    "doc_support": "Learners can ask questions in the course forum or the community Slack. Replies usually "
    "come within one business day.",
    "doc_pom": "The framework section teaches the Page Object Model, and refactors a flat test file into "
    "page classes with reusable methods.",
    "doc_version": "The course material was last updated in March 2026 to cover Selenium 4.30 and Python 3.13.",
    "doc_advanced": "The advanced module assumes you already know Python functions and classes, and it does "
    "not repeat basic syntax.",
    "doc_refund": "The refund policy allows a full refund within 14 days of purchase for any course.",
    "doc_instructor": "The instructor has 12 years of experience in test automation and speaks at "
    "SeleniumConf every year.",
    "doc_cypress": "Cypress is a JavaScript end-to-end framework. It runs only in Chromium based browsers "
    "and has no Python bindings.",
    "doc_survey": "The annual testing survey reports that Playwright adoption doubled among frontend teams "
    "last year.",
    "doc_license": "Course materials are licensed for personal use only and must not be redistributed.",
    "doc_exam": "There is no final exam in the course. Completion is tracked by lecture progress.",

    # ---- 同主题干扰文档（v3 新增）----
    # 故意和正式文档讲同一件事但细节不同：考验检索能不能把"对的那篇"排到前面
    "doc_articles_2025": "There are 18 articles in the Selenium WebDriver Python course according to the "
    "2025 release notes.",
    "doc_articles_split": "In the Selenium WebDriver Python course, 8 of the articles belong to the "
    "advanced module.",
    "doc_resources_2025": "The course shipped 9 downloadable resources before the 2026 edition.",
    "doc_price_2025": "The course was priced at 149 USD before the 2026 price update.",
    "doc_browsers_note": "Chrome and Edge support the examples fully; Firefox needs version 120 or newer.",
}

IRRELEVANT = ["doc_cypress", "doc_survey", "doc_license"]

STOPWORDS = {"the", "are", "there", "in", "is", "and", "for", "what", "how", "many", "does", "do", "of",
             "to", "a", "an", "you", "your", "it", "also", "only", "any", "with", "that", "this", "be",
             "can", "i", "my", "me", "need", "which", "why", "not", "was", "were", "has", "have",
             # "course" 几乎每篇文档都有，留着它会淹没真正的区分词
             "course"}


def tokenize(text):
    return {w for w in re.findall(r"[a-z0-9]+", text.lower()) if len(w) > 2 and w not in STOPWORDS}


def retrieve(question, mode, top_k=5):
    """极简 BM25 风格检索：按关键词重合度排序，并用文档长度做归一化。

    长度归一化会让"短小但命中关键词"的文档排到长文档前面，
    这正是同主题干扰文档能起作用的原因（也更接近真实向量检索的行为）。
    """
    if mode == "degraded":
        return IRRELEVANT[:top_k]

    q_tokens = tokenize(question)
    scored = []
    for doc_id, text in CORPUS.items():
        d_tokens = tokenize(text)
        overlap = len(q_tokens & d_tokens)
        if overlap:
            score = overlap / (1.0 + math.log(len(d_tokens)))
            scored.append((score, doc_id))
    scored.sort(key=lambda pair: (-pair[0], pair[1]))
    picked = [doc_id for _, doc_id in scored[:top_k]]

    for doc_id in CORPUS:  # 保证至少返回 top_k 篇，模拟真实系统的固定召回数
        if len(picked) >= top_k:
            break
        if doc_id not in picked:
            picked.append(doc_id)
    return picked[:top_k]


def generate_answer(doc_ids, mode, style=None):
    """正常模式：答案来自检索到的文档。

    style 控制答案风格，用来模拟真实系统的两类典型缺陷：
      concise  只陈述文档里有的内容            -> faithfulness 应该满分
      chatty   末尾追加一句"无出处"的总结陈词   -> faithfulness 应该掉分
                （真实系统极常见的"过度概括"毛病）
    """
    if mode == "degraded":
        return "The course contains 30 articles and 10 downloadable resources."
    sentences = [s.strip() for s in CORPUS[doc_ids[0]].split(".") if s.strip()]
    answer = f"According to the course documentation, {'. '.join(sentences[:2])}."
    if style == "chatty":
        answer += " Overall, this course is a complete and well structured package for beginners."
    return answer


class Handler(BaseHTTPRequestHandler):
    def _send(self, payload, status=200):
        body = json.dumps(payload, ensure_ascii=False).encode("utf-8")
        self.send_response(status)
        self.send_header("Content-Type", "application/json; charset=utf-8")
        self.send_header("Content-Length", str(len(body)))
        self.end_headers()
        self.wfile.write(body)

    def do_GET(self):
        if urlparse(self.path).path == "/health":
            self._send({"status": "ok", "default_mode": SERVER_MODE,
                        "answer_style": SERVER_ANSWER_STYLE, "docs": len(CORPUS)})
        else:
            self._send({"error": "not found"}, 404)

    def do_POST(self):
        parsed = urlparse(self.path)
        if parsed.path != "/ask":
            self._send({"error": "not found"}, 404)
            return
        mode = parse_qs(parsed.query).get("mode", [SERVER_MODE])[0]
        try:
            length = int(self.headers.get("Content-Length", 0))
            payload = json.loads(self.rfile.read(length) or b"{}")
            question = payload.get("question", "")
        except (ValueError, json.JSONDecodeError):
            self._send({"error": "invalid json body"}, 400)
            return
        doc_ids = retrieve(question, mode)
        self._send({
            "answer": generate_answer(doc_ids, mode, SERVER_ANSWER_STYLE),
            "retrieved_docs": [{"page_content": CORPUS[doc_id]} for doc_id in doc_ids],
        })

    def log_message(self, fmt, *args):
        print(f"[mock-rag] {fmt % args}")


SERVER_MODE = os.getenv("MOCK_RAG_MODE", "normal")
SERVER_ANSWER_STYLE = os.getenv("MOCK_ANSWER_STYLE", "chatty")

if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("--mode", choices=["normal", "degraded"], default=SERVER_MODE)
    parser.add_argument("--answer-style", choices=["concise", "chatty"], default=SERVER_ANSWER_STYLE)
    parser.add_argument("--port", type=int, default=int(os.getenv("MOCK_RAG_PORT", "8000")))
    args = parser.parse_args()
    SERVER_MODE = args.mode
    SERVER_ANSWER_STYLE = args.answer_style
    print(f"[mock-rag] serving on http://127.0.0.1:{args.port}  "
          f"mode={SERVER_MODE}  answer_style={SERVER_ANSWER_STYLE}  docs={len(CORPUS)}")
    ThreadingHTTPServer(("127.0.0.1", args.port), Handler).serve_forever()
