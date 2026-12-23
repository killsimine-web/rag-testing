"""接口测试公共设施：造独立用户、拿登录态、统一请求入口。

设计要点：
1. 每个测试用户用随机用户名注册，避免污染已有数据
2. 用 requests.Session 保存 cookie，天然支持 Flask 的 session 鉴权
3. 提供 anon / user_a / user_b 三种身份，用来测鉴权和越权
"""

import os
import time
import uuid

import pytest
import requests

BASE_URL = os.getenv("PORT_RAG_URL", "http://127.0.0.1:5000")


def _new_session(username=None):
    """注册一个随机用户并登录，返回带 cookie 的 Session。"""
    username = username or f"apitest_{uuid.uuid4().hex[:8]}"
    password = "Test@123456"

    s = requests.Session()
    s.post(
        f"{BASE_URL}/register",
        data={"username": username, "password": password, "password2": password},
        timeout=10,
        allow_redirects=True,
    )
    resp = s.post(
        f"{BASE_URL}/login",
        data={"username": username, "password": password},
        timeout=10,
        allow_redirects=True,
    )
    assert resp.status_code == 200, f"登录失败：{resp.status_code}"
    return s, username


@pytest.fixture(scope="session")
def anon():
    """未登录的客户端。"""
    s = requests.Session()
    yield s
    s.close()


@pytest.fixture(scope="session")
def user_a():
    s, name = _new_session()
    yield s, name
    s.close()


@pytest.fixture(scope="session")
def user_b():
    s, name = _new_session()
    yield s, name
    s.close()


@pytest.fixture
def session_id(user_a):
    """user_a 名下的一个空会话，用于参数校验和越权测试。"""
    s, _ = user_a
    resp = s.post(f"{BASE_URL}/api/chat/new", timeout=10)
    assert resp.status_code == 200, f"创建会话失败：{resp.status_code}"
    return resp.json()["id"]
