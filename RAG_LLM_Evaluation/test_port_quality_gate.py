"""港口问答系统质量门禁：把 v7 基线阈值写成断言。

用法：
    # 全量 20 条
    $env:RAG_API_URL="http://127.0.0.1:5000/api/eval/ask"
    python -m pytest test_port_quality_gate.py -v

    # 冒烟 4 条（每次提交用）
    $env:EVAL_SCOPE="smoke"
    python -m pytest test_port_quality_gate.py -v

设计要点：
    1. 评测只跑一次（session 级 fixture），所有断言共享同一份分数
    2. 断言分两层：均值（整体退化）+ 分桶（normal 桶应接近满分）+ 单条地板
    3. answer_relevancy 不进门禁：它把"部分回答并说明缺失"判为 noncommittal 直接乘 0，
       属于指标局限而非质量退化（详见 RAGAS_打分机制.md 第九节）

注意：本文件会真实调用被测系统和大模型，全量约 9 分钟。
"""

import json
import math
import os
from datetime import datetime
from pathlib import Path

import pytest
import requests
from dotenv import load_dotenv
from langchain_openai import ChatOpenAI, OpenAIEmbeddings
from ragas import EvaluationDataset, SingleTurnSample, evaluate
from ragas.embeddings import LangchainEmbeddingsWrapper
from ragas.llms import LangchainLLMWrapper
from ragas.metrics import (
    Faithfulness,
    LLMContextPrecisionWithReference,
    LLMContextRecall,
    ResponseRelevancy,
)
from ragas.run_config import RunConfig

from utils import get_llm_response

load_dotenv()

PROJECT_DIR = Path(__file__).parent.absolute()
EVAL_SET = PROJECT_DIR / "testdata" / "eval_set_port_v2.json"
RAG_API_URL = os.getenv("RAG_API_URL", "http://127.0.0.1:5000/api/eval/ask")
BASE_URL = os.getenv("PORT_RAG_URL", "http://127.0.0.1:5000")

PRECISION = "llm_context_precision_with_reference"
RECALL = "context_recall"
FAITHFULNESS = "faithfulness"
RELEVANCY = "answer_relevancy"

# 每个指标适用的桶（依据见 RAGAS_打分机制.md 第九节）
#   precision 要求知识库能完整支撑答案，partial_kb 天然为 0
#   recall 需要正向可归因的 reference，out_of_scope 的否定式写法会假阳性
METRIC_SCOPE = {
    PRECISION: {"normal", "edge", "cross_doc"},
    RECALL: {"normal", "edge", "cross_doc", "partial_kb"},
    FAITHFULNESS: {"normal", "edge", "cross_doc", "partial_kb"},
}

# ---- 阈值来自 baseline_port_v7_*.json ----
# 定阈值原则：留出正常波动余量，但不能宽到"真退化了也放过"
MEAN_THRESHOLDS = {
    PRECISION: 0.75,     # v7 mean 0.893（baseline 里 p16=0.0 是裁判异常，故留余量）
    RECALL: 0.80,        # v7 mean 0.853
    FAITHFULNESS: 0.80,  # v7 mean 0.867
}

BUCKET_THRESHOLDS = {
    # normal 桶是"知识库完整、问题标准"的，必须接近满分
    "normal": {PRECISION: 0.90, RECALL: 0.90, FAITHFULNESS: 0.90},
    # edge 桶用同义转述/模糊问法，召回不能掉
    "edge": {RECALL: 0.90},
}

# 单条地板：任何一条低于它，说明某类问题彻底崩了，均值掩盖不了
# precision 不设地板：baseline 里 p16 的 precision 被判 0（同时 recall=1.0、faithfulness=1.0），
# 属于裁判模型自相矛盾，设地板会每次都误红
HARD_FLOOR = {
    FAITHFULNESS: 0.40,  # in-scope 最低 0.500
}

# 地板允许的越线条数：LLM 裁判有噪声，单条偶发越线不阻断，2 条以上才判系统性退化
# 实测依据：同一套数据下 p17（cross_doc）的 faithfulness 在 0.200~0.500 之间跳动，
# 它需要拼接两篇文档作答，陈述多、被判定无出处的概率天然偏高
FLOOR_TOLERANCE = 1

# 允许"没打出分"的条数。nan 是 evaluate() 吞掉异常后的占位值，不等于 0 分也不等于通过。
# 冒烟层跳过均值断言，而 nan 与地板的比较恒为 False，所以 nan 会静默通过——必须单独拦。
NAN_TOLERANCE = 1

# ---- CI 分层 ----
# 冒烟层要挑"失败信号最强"的样本，不是随机抽
SMOKE_IDS = {"p01", "p05", "p10", "p20"}


@pytest.fixture(scope="session")
def eval_scope():
    return os.getenv("EVAL_SCOPE", "full")


@pytest.fixture(scope="session")
def cases(eval_scope):
    all_cases = json.loads(EVAL_SET.read_text(encoding="utf-8"))
    if eval_scope == "smoke":
        return [case for case in all_cases if case["id"] in SMOKE_IDS]
    return all_cases


@pytest.fixture(scope="session")
def evaluation(cases):
    """跑一次评测，返回 {case_id: {metric: score}}。"""
    try:
        requests.get(BASE_URL, timeout=5)
    except requests.RequestException:
        pytest.skip(f"被测系统不可用：{BASE_URL}（先启动 port_rag/app.py）")

    llm = ChatOpenAI(
        model=os.getenv("JUDGE_MODEL", "gpt-4"),
        base_url=os.getenv("OPENAI_BASE_URL") or None,
        api_key=os.getenv("OPENAI_API_KEY", "sk-placeholder"),
        temperature=0,
    )
    judge = LangchainLLMWrapper(llm)
    embeddings = OpenAIEmbeddings(
        model=os.getenv("EMBEDDING_MODEL", "BAAI/bge-m3"),
        base_url=os.getenv("OPENAI_BASE_URL") or None,
        api_key=os.getenv("OPENAI_API_KEY", "sk-placeholder"),
        check_embedding_ctx_length=False,
    )

    metrics = [
        LLMContextPrecisionWithReference(llm=judge),
        LLMContextRecall(llm=judge),
        Faithfulness(llm=judge),
        ResponseRelevancy(llm=judge, embeddings=LangchainEmbeddingsWrapper(embeddings), strictness=1),
    ]

    samples = []
    fallback_ids = set()
    for case in cases:
        response = get_llm_response({"question": case["question"]})
        contexts = [doc["page_content"] for doc in response["retrieved_docs"]]
        if not contexts:
            fallback_ids.add(case["id"])
        samples.append(
            SingleTurnSample(
                user_input=case["question"],
                response=response["answer"],
                retrieved_contexts=contexts,
                reference=case["reference"],
            )
        )

    print(f"\n[gate] 评测开始 {datetime.now():%H:%M:%S}  scope={os.getenv('EVAL_SCOPE', 'full')}  cases={len(cases)}")
    if fallback_ids:
        print(f"[gate] 降级回答样本：{sorted(fallback_ids)}")
    results = evaluate(
        dataset=EvaluationDataset(samples),
        metrics=metrics,
        run_config=RunConfig(max_workers=3, timeout=180),
    )
    df = results.to_pandas()

    scores = {}
    for i, case in enumerate(cases):
        scores[case["id"]] = {
            "category": case["category"],
            **{m.name: float(df[m.name].iloc[i]) for m in metrics},
        }

    print("\n[gate] 逐条分数")
    for case_id, row in scores.items():
        print(f"  {case_id:<5}{row['category']:<14}"
              f"prec={row[PRECISION]:.3f}  rec={row[RECALL]:.3f}  faith={row[FAITHFULNESS]:.3f}")
    return scores


def _mean(values):
    # nan 不参与均值：它代表"没打出来"，混进去会让整个均值失效
    finite = [v for v in values if not math.isnan(v)]
    return sum(finite) / len(finite) if finite else 0.0


@pytest.mark.parametrize("metric", MEAN_THRESHOLDS)
def test_no_unscored_samples(evaluation, metric):
    """第零层：先确认每条都打出了分，再谈分数高低。"""
    scope = METRIC_SCOPE[metric]
    ids = [cid for cid, row in evaluation.items() if row["category"] in scope]
    bad = [cid for cid in ids if math.isnan(evaluation[cid][metric])]
    assert len(bad) <= NAN_TOLERANCE, (
        f"{metric} 有 {len(bad)} 条没打出分（容忍 {NAN_TOLERANCE} 条）：{bad}"
        "；这是评测管道故障，不是质量退化"
    )


@pytest.mark.parametrize("metric", MEAN_THRESHOLDS)
def test_mean_above_threshold(evaluation, metric, eval_scope):
    """第一层：整体均值不能低于基线阈值。

    冒烟层跳过：4 条样本的均值方差太大，而 AI 生成和裁判打分本身有抖动，
    实测出现过"同一套代码、同一套数据，冒烟均值断言间歇性变红"的情况。
    冒烟层的职责只是判断"系统还能不能继续测"，退化判断交给全量。
    """
    if eval_scope == "smoke":
        pytest.skip("冒烟层样本量不足以支撑均值判断，均值门禁只在全量评测里生效")
    scope = METRIC_SCOPE[metric]
    ids = [cid for cid, row in evaluation.items() if row["category"] in scope]
    assert ids, f"评测集里没有 {metric} 适用的样本"
    mean = _mean([evaluation[cid][metric] for cid in ids])
    threshold = MEAN_THRESHOLDS[metric]
    # nan 排到最后，避免"最差三条"里混进 nan 把真实的最低分挤掉
    worst = sorted(ids, key=lambda cid: (math.isnan(evaluation[cid][metric]), evaluation[cid][metric]))[:3]
    detail = ", ".join(f"{cid}={evaluation[cid][metric]:.3f}" for cid in worst)
    assert mean >= threshold, (
        f"{metric} 均值 {mean:.3f} 低于阈值 {threshold:.3f}，最差三条：{detail}"
    )


@pytest.mark.parametrize("bucket", BUCKET_THRESHOLDS)
def test_bucket_above_threshold(evaluation, bucket, eval_scope):
    """第二层：简单题和边界题不能退化。"""
    if eval_scope == "smoke":
        pytest.skip("冒烟层样本不足以代表分桶分布，分桶门禁只在全量评测里生效")
    ids = [cid for cid, row in evaluation.items() if row["category"] == bucket]
    if not ids:
        pytest.skip(f"评测集里没有 {bucket} 桶的数据")
    for metric, threshold in BUCKET_THRESHOLDS[bucket].items():
        mean = _mean([evaluation[cid][metric] for cid in ids])
        assert mean >= threshold, (
            f"{bucket} 桶 {metric} 均值 {mean:.3f} 低于阈值 {threshold:.3f}"
        )


@pytest.mark.parametrize("metric", HARD_FLOOR)
def test_no_total_collapse(evaluation, metric):
    """第三层：单条地板，防止某一类问题彻底崩掉。"""
    floor = HARD_FLOOR[metric]
    scope = METRIC_SCOPE[metric]
    broken = {
        cid: row[metric]
        for cid, row in evaluation.items()
        if row["category"] in scope and row[metric] < floor
    }
    assert len(broken) <= FLOOR_TOLERANCE, (
        f"{metric} 有 {len(broken)} 条低于地板 {floor}（容忍 {FLOOR_TOLERANCE} 条）："
        + ", ".join(f"{cid}={score:.3f}" for cid, score in broken.items())
    )
