"""质量门禁：把基线阈值写成断言，跑一条命令就出红绿。

用法：
    python -m pytest test_quality_gate.py -v

设计要点：
    1. 评测只跑一次（session 级 fixture），三组断言共享同一份分数
       —— 否则每加一条断言就翻一倍 LLM 成本
    2. 断言分三层：
       - 均值门禁：整体有没有退化（主要门禁）
       - 分桶门禁：normal 桶是"系统应该答对"的，要求更高
       - 单条地板：防止某一类问题彻底崩掉（均值看不出来）
    3. recall / faithfulness 暂不设阈值，因为当前评测集上它们全 1.0（饱和，见 RAGAS_打分机制.md 第七节）

注意：本文件会真实调用被测系统和大模型，跑一次约 4 分钟、几十次 LLM 调用。
"""

import asyncio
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
EVAL_SET = PROJECT_DIR / "testdata" / "eval_set_v2.json"

PRECISION = "llm_context_precision_with_reference"
RECALL = "context_recall"
FAITHFULNESS = "faithfulness"
RELEVANCY = "answer_relevancy"

# ---- 阈值（来自 baseline_v7 的分布，见 RAGAS_打分机制.md 第八节）----
# 每个指标看的桶不一样：
#   precision / recall 只在"知识库完整"的桶上有意义
#   partial_kb 桶的 precision 天然为 0（参考信息库里就没有），只在 recall 上做要求
METRIC_SCOPE = {
    PRECISION: {"normal", "edge"},
    RECALL: {"normal", "edge", "partial_kb"},
    FAITHFULNESS: {"normal", "edge", "partial_kb"},
    RELEVANCY: {"normal", "edge", "partial_kb"},
}

MEAN_THRESHOLDS = {
    PRECISION: 0.45,      # normal+edge: mean 0.865, P5 0.458
    RECALL: 0.70,         # 全部 in-scope: mean 0.900（partial_kb 恒为 0.5）
    FAITHFULNESS: 0.50,   # mean 0.663, P5 0.492
    RELEVANCY: 0.55,      # mean 0.743, P5 0.574
}

BUCKET_THRESHOLDS = {
    "normal": {PRECISION: 0.80, FAITHFULNESS: 0.55, RELEVANCY: 0.65},
    # 知识库覆盖度专项：partial_kb 桶的召回至少要覆盖一半信息（baseline 0.500）
    "partial_kb": {RECALL: 0.40},
}

# 单条地板：任何一条低于这个分数，说明某一类问题彻底失效，均值掩盖不了
HARD_FLOOR = {
    PRECISION: 0.30,
    FAITHFULNESS: 0.30,   # c13 只有 0.333，地板必须低于它，否则每次都误红
    RELEVANCY: 0.40,
}

# 允许"没打出分"的条数。nan 不等于 0 分，也不等于通过，它是评测管道本身的故障：
# evaluate() 把异常吞成 nan 后继续跑，于是均值变成 nan，断言恒假。
# 实测原因：GitHub 的 runner 在海外，调国内模型接口偶发跨境超时。
# 容忍 1 条算基础设施抖动；2 条以上说明不是偶发，必须查而不是放宽阈值。
NAN_TOLERANCE = 1



# ---- CI 分层 ----
# EVAL_SCOPE=smoke 时只跑这 4 条，用于每次提交；不设则跑全量 20 条。
# 选样原则不是随机抽，而是挑"失败信号最强"的：
#   c01 能反映检索排序问题（precision 0.333）
#   c03 正常题基线（1.000），用来看是否整体退化
#   c15 边界题（Safari 拒答/覆盖），检查边界处理
#   c17 应拒答题，检查是否乱编
SMOKE_IDS = {"c01", "c03", "c15", "c17"}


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
    """跑一次完整评测，返回 {case_id: {metric: score}}。"""
    rag_api = os.getenv("RAG_API_URL", "http://127.0.0.1:8000/ask")
    try:
        requests.get(rag_api.replace("/ask", "/health"), timeout=3)
    except requests.RequestException:
        pytest.skip(f"被测系统不可用：{rag_api}（先启动 mock_rag_server.py）")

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
    for case in cases:
        response = get_llm_response({"question": case["question"]})
        samples.append(
            SingleTurnSample(
                user_input=case["question"],
                response=response["answer"],
                retrieved_contexts=[doc["page_content"] for doc in response["retrieved_docs"]],
                reference=case["reference"],
            )
        )

    print(f"\n[gate] 评测开始 {datetime.now():%H:%M:%S}  scope={os.getenv('EVAL_SCOPE', 'full')}  cases={len(cases)}")
    results = evaluate(
        dataset=EvaluationDataset(samples),
        metrics=metrics,
        run_config=RunConfig(max_workers=6, timeout=180),
    )
    df = results.to_pandas()

    scores = {}
    for i, case in enumerate(cases):
        scores[case["id"]] = {
            "category": case["category"],
            "question": case["question"],
            **{m.name: float(df[m.name].iloc[i]) for m in metrics},
        }

    # 批量打分为了速度开了 6 并发，个别样本会因超时/限流被 evaluate() 吞成 nan。
    # 这里对没得分的样本单条重跑一次（串行，压力小），并且把真实异常打出来——
    # 只用 evaluate() 的话永远只能看到"没分"，看不到"为什么没分"。
    for i, case in enumerate(cases):
        for metric in metrics:
            if not math.isnan(scores[case["id"]][metric.name]):
                continue
            try:
                value = float(asyncio.run(metric.single_turn_ascore(samples[i])))
                scores[case["id"]][metric.name] = value
                print(f"[gate] 单条重试成功 {case['id']}.{metric.name} = {value:.3f}")
            except Exception as e:
                print(f"[gate] 单条重试失败 {case['id']}.{metric.name}: {type(e).__name__}: {e}")

    print("\n[gate] 逐条分数")
    for case_id, row in scores.items():
        print(f"  {case_id:<5}{row['category']:<14}"
              f"prec={row[PRECISION]:.3f}  relev={row[RELEVANCY]:.3f}")

    # nan 是 evaluate() 吞掉异常后填的占位值，必须单独报出来，
    # 否则混进均值里只会得到一句"均值 nan"，看不出是哪条、哪个指标出了问题
    unscored = [
        f"{cid}.{metric}"
        for cid, row in scores.items()
        for metric in (PRECISION, RECALL, FAITHFULNESS, RELEVANCY)
        if math.isnan(row[metric])
    ]
    if unscored:
        print(f"[gate] 未能打分的样本（{len(unscored)} 条）：{', '.join(unscored)}")
    return scores


def _mean(values):
    # nan 不参与均值：它代表"没打出来"，混进去会让整个均值失效
    finite = [v for v in values if not math.isnan(v)]
    return sum(finite) / len(finite) if finite else 0.0


def _in_scope_ids(evaluation, metric):
    scope = METRIC_SCOPE[metric]
    return [cid for cid, row in evaluation.items() if row["category"] in scope]


@pytest.mark.parametrize("metric", MEAN_THRESHOLDS)
def test_no_unscored_samples(evaluation, metric):
    """第零层：先确认每条都打出了分，再谈分数高低。

    nan 会被 evaluate() 静默填充，直接混进均值时只得到"均值 nan"，
    既看不出哪条样本、也看不出是哪个指标，误导性极强。
    """
    ids = _in_scope_ids(evaluation, metric)
    bad = [cid for cid in ids if math.isnan(evaluation[cid][metric])]
    assert len(bad) <= NAN_TOLERANCE, (
        f"{metric} 有 {len(bad)} 条没打出分（容忍 {NAN_TOLERANCE} 条）：{bad}"
        "；这是评测管道故障，不是质量退化，先查超时/限流再谈阈值"
    )


@pytest.mark.parametrize("metric", MEAN_THRESHOLDS)
def test_mean_above_threshold(evaluation, metric):
    """第一层：整体均值不能低于基线阈值。"""
    ids = _in_scope_ids(evaluation, metric)
    values = [evaluation[cid][metric] for cid in ids]
    mean = _mean(values)
    threshold = MEAN_THRESHOLDS[metric]
    # nan 排到最后，避免"最差三条"里混进 nan 把真实的最低分挤掉
    worst = sorted(ids, key=lambda cid: (math.isnan(evaluation[cid][metric]), evaluation[cid][metric]))[:3]
    detail = ", ".join(f"{cid}={evaluation[cid][metric]:.3f}" for cid in worst)
    assert mean >= threshold, (
        f"{metric} 均值 {mean:.3f} 低于阈值 {threshold:.3f}，最差三条：{detail}"
    )


@pytest.mark.parametrize("bucket", BUCKET_THRESHOLDS)
def test_bucket_above_threshold(evaluation, bucket, eval_scope):
    """第二层：normal 桶是系统应该答对的，要求更高。"""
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
    """第三层：单条地板，防止某一类问题彻底崩掉（均值看不出来）。"""
    floor = HARD_FLOOR[metric]
    scope = METRIC_SCOPE[metric]
    broken = {
        cid: row[metric]
        for cid, row in evaluation.items()
        if row["category"] in scope and row[metric] < floor
    }
    assert not broken, (
        f"{metric} 有 {len(broken)} 条低于地板 {floor}："
        + ", ".join(f"{cid}={score:.3f}" for cid, score in broken.items())
    )
