import json
import os
from pathlib import Path

import requests

DEFAULT_RAG_API_URL = "http://127.0.0.1:8000/ask"


def load_test_data(filename):
    project_directory = Path(__file__).parent.absolute()
    test_data_path = project_directory/"testdata"/filename
    with open(test_data_path) as f:
        return json.load(f)


def get_llm_response(test_data):
    """调用被测 RAG 接口。地址走环境变量，方便在真实系统和本地 mock 之间切换。"""
    rag_api_url = os.getenv("RAG_API_URL", DEFAULT_RAG_API_URL)
    responseDict = requests.post(rag_api_url,
                                 json={
                                     "question": test_data["question"],
                                     "chat_history": [
                                     ]
                                 },
                                 headers={"X-Eval-Token": os.getenv("EVAL_API_TOKEN", "")},
                                 timeout=120).json()
    return responseDict
