import os

import pytest
from langchain_openai import ChatOpenAI, OpenAIEmbeddings
from ragas.embeddings import LangchainEmbeddingsWrapper
from ragas.llms import LangchainLLMWrapper
from dotenv import load_dotenv

load_dotenv()


@pytest.fixture
def llm_wrapper():
    """裁判模型。默认 gpt-4；用 OPENAI_BASE_URL + JUDGE_MODEL 换成任意 OpenAI 兼容模型。"""
    llm = ChatOpenAI(
        model=os.getenv("JUDGE_MODEL", "gpt-4"),
        base_url=os.getenv("OPENAI_BASE_URL") or None,
        api_key=os.getenv("OPENAI_API_KEY", "sk-placeholder"),
        temperature=0,
    )
    lang_chain_llm = LangchainLLMWrapper(llm)
    return lang_chain_llm


@pytest.fixture
def embeddings_wrapper():
    """向量模型。response relevancy 这类指标要用它算语义相似度。"""
    embeddings = OpenAIEmbeddings(
        model=os.getenv("EMBEDDING_MODEL", "BAAI/bge-m3"),
        base_url=os.getenv("OPENAI_BASE_URL") or None,
        api_key=os.getenv("OPENAI_API_KEY", "sk-placeholder"),
        # 关键：第三方兼容接口不接受 token 数组，必须让它直接传原始文本
        check_embedding_ctx_length=False,
    )
    return LangchainEmbeddingsWrapper(embeddings)
