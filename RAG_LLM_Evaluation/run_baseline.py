"""基线跑分：批量执行评测集，产出分数分布与阈值建议。

用法：
    python run_baseline.py                       # 跑全量评测集
    python run_baseline.py --limit 3             # 只跑前 3 条（调试用）
    python run_baseline.py --eval-set testdata/eval_set_v1.json

产物：
    baseline/baseline_<版本>_<时间戳>.json   原始逐条分数 + 分桶统计 + 阈值建议

设计说明：
    - 这里用 ragas 的 evaluate() 批量接口，因为目标是"算分布"，不是"做断言"
    - CI 门禁应该用 single_turn_ascore + pytest assert，两者分工不同
"""

import argparse
import json
import os
import statistics
from datetime import datetime
from pathlib import Path

import numpy as np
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
IN_SCOPE = {"normal", "edge", "cross_doc", "partial_kb"}  # "系统应该能答"的桶，用来定门禁阈值

# 每个指标适用的桶：不同桶对同一指标的含义不同，混在一起会污染分布
METRIC_SCOPE = {
    # precision 要求知识库能完整支撑答案，partial_kb / out_of_scope 天然为 0
    "llm_context_precision_with_reference": {"normal", "edge", "cross_doc"},
    # recall 需要 reference 是"可归因的正向事实"，out_of_scope 的否定式 reference 会假阳性
    "context_recall": {"normal", "edge", "cross_doc", "partial_kb"},
    # 降级回答用的是模型通用知识，没有 context 支撑，faithfulness 天然为 0，必须排除
    "faithfulness": {"normal", "edge", "cross_doc", "partial_kb"},
    # 改成"降级+标注"后，out_of_scope 不再是拒答，relevancy 恢复可用
    "answer_relevancy": {"normal", "edge", "cross_doc", "partial_kb", "out_of_scope"},
}


def build_metrics():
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
    embed = LangchainEmbeddingsWrapper(embeddings)

    return [
        # 用 with_reference 版本：锚点是标准答案，能真正检验"检索回来的文档对不对题"
        # （without_reference 版本用模型答案当锚点，答案本身就是从 top1 文档抄的，会自我验证）
        LLMContextPrecisionWithReference(llm=judge),
        LLMContextRecall(llm=judge),
        Faithfulness(llm=judge),
        # strictness=1：兼容不支持 n>1 的第三方接口
        ResponseRelevancy(llm=judge, embeddings=embed, strictness=1),
    ]


def build_dataset(cases):
    """构造评测数据集，同时记录哪些样本走了降级回答（检索无命中）。"""
    samples = []
    fallback_idx = set()
    for i, case in enumerate(cases):
        response = get_llm_response({"question": case["question"]})
        contexts = [doc["page_content"] for doc in response["retrieved_docs"]]
        if not contexts:
            fallback_idx.add(i)
        samples.append(
            SingleTurnSample(
                user_input=case["question"],
                response=response["answer"],
                retrieved_contexts=contexts,
                reference=case["reference"],
            )
        )
    return EvaluationDataset(samples), fallback_idx


def describe(values):
    """对一组分数做描述性统计。"""
    clean = [v for v in values if v == v]  # 过滤 NaN
    if not clean:
        return {"n": 0}
    return {
        "n": len(clean),
        "mean": round(statistics.fmean(clean), 4),
        "std": round(statistics.pstdev(clean) if len(clean) > 1 else 0.0, 4),
        "min": round(min(clean), 4),
        "p5": round(float(np.percentile(clean, 5)), 4),
        "p50": round(float(np.percentile(clean, 50)), 4),
        "p95": round(float(np.percentile(clean, 95)), 4),
        "max": round(max(clean), 4),
    }


def suggest_threshold(stat):
    """均值 - 2 倍标准差，约覆盖 95% 的正常波动；再和 P5 对照。"""
    if not stat.get("n"):
        return None
    mean, std, p5 = stat["mean"], stat["std"], stat["p5"]
    return {
        "mean_minus_2std": round(max(mean - 2 * std, 0.0), 2),
        "p5": p5,
        "recommended": round(max(min(mean - 2 * std, p5), 0.0), 2),
        "note": "样本量小时 mean-2std 可能低于 p5，取两者较小值更保守",
    }


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--eval-set", default="testdata/eval_set_v1.json")
    parser.add_argument("--version", default="v1")
    parser.add_argument("--limit", type=int, default=0)
    parser.add_argument("--workers", type=int, default=4)
    args = parser.parse_args()

    cases = json.loads((PROJECT_DIR / args.eval_set).read_text(encoding="utf-8"))
    if args.limit:
        cases = cases[: args.limit]

    metrics = build_metrics()
    metric_names = [m.name for m in metrics]

    print(f"[baseline] cases={len(cases)}  metrics={metric_names}")
    print(f"[baseline] judge={os.getenv('JUDGE_MODEL')}  rag_api={os.getenv('RAG_API_URL')}")
    print("[baseline] 开始批量评测，耐心等待 ...")

    dataset, fallback_idx = build_dataset(cases)
    if fallback_idx:
        print(f"[baseline] 降级回答样本 {len(fallback_idx)} 条：{sorted(cases[i]['id'] for i in fallback_idx)}")
    results = evaluate(
        dataset=dataset,
        metrics=metrics,
        run_config=RunConfig(max_workers=args.workers, timeout=180),
    )

    df = results.to_pandas()
    scores = {name: [float(v) for v in df[name].tolist()] for name in metric_names}

    # 逐条明细
    rows = []
    for i, case in enumerate(cases):
        rows.append({
            "id": case["id"],
            "category": case["category"],
            "question": case["question"],
            "scores": {name: (None if scores[name][i] != scores[name][i] else round(scores[name][i], 4))
                       for name in metric_names},
        })

    # 降级样本（无检索上下文）的答案里带"未收录/推测"措辞，会被 relevancy 的
    # noncommittal 判定直接乘 0——那是对正确行为的惩罚，不是质量退化，必须排除
    FALLBACK_EXCLUDED = {"answer_relevancy"}

    # 分桶统计
    by_category = {}
    for category in sorted({c["category"] for c in cases}):
        idx = [i for i, c in enumerate(cases) if c["category"] == category]
        by_category[category] = {
            name: describe([
                scores[name][i] for i in idx
                if not (name in FALLBACK_EXCLUDED and i in fallback_idx)
            ])
            for name in metric_names
        }

    # 门禁阈值：每个指标看的桶不同（partial_kb 的 precision 天然为 0，不能算进去）
    overall_in_scope = {}
    for name in metric_names:
        scope = METRIC_SCOPE.get(name, IN_SCOPE)
        idx = [
            i for i, c in enumerate(cases)
            if c["category"] in scope and not (name in FALLBACK_EXCLUDED and i in fallback_idx)
        ]
        overall_in_scope[name] = describe([scores[name][i] for i in idx])
    thresholds = {name: suggest_threshold(overall_in_scope[name]) for name in metric_names}

    payload = {
        "version": args.version,
        "created_at": datetime.now().isoformat(timespec="seconds"),
        "eval_set": args.eval_set,
        "judge_model": os.getenv("JUDGE_MODEL"),
        "embedding_model": os.getenv("EMBEDDING_MODEL"),
        "rag_api": os.getenv("RAG_API_URL"),
        "sample_count": len(cases),
        "samples": rows,
        "stats": {
            "overall_all": {name: describe(scores[name]) for name in metric_names},
            "overall_in_scope": overall_in_scope,
            "by_category": by_category,
        },
        "thresholds_in_scope": thresholds,
    }

    out_dir = PROJECT_DIR / "baseline"
    out_dir.mkdir(exist_ok=True)
    out_path = out_dir / f"baseline_{args.version}_{datetime.now():%Y%m%d_%H%M%S}.json"
    out_path.write_text(json.dumps(payload, ensure_ascii=False, indent=2), encoding="utf-8")

    # ---- 打印报告 ----
    print("\n=== per-sample scores ===")
    header = f"{'id':<5}{'category':<14}" + "".join(f"{n[:12]:>14}" for n in metric_names)
    print(header)
    for row in rows:
        line = f"{row['id']:<5}{row['category']:<14}"
        for name in metric_names:
            value = row["scores"][name]
            line += f"{'nan' if value is None else f'{value:.3f}':>14}"
        print(line)

    print("\n=== in-scope distribution (normal + edge) ===")
    print(f"{'metric':<16}{'n':>4}{'mean':>9}{'std':>9}{'min':>9}{'p5':>9}{'p50':>9}{'p95':>9}")
    for name in metric_names:
        s = overall_in_scope[name]
        if not s.get("n"):
            continue
        print(f"{name:<16}{s['n']:>4}{s['mean']:>9.3f}{s['std']:>9.3f}"
              f"{s['min']:>9.3f}{s['p5']:>9.3f}{s['p50']:>9.3f}{s['p95']:>9.3f}")

    print("\n=== by category (mean) ===")
    print(f"{'category':<16}" + "".join(f"{n[:12]:>14}" for n in metric_names))
    for category, stat in by_category.items():
        line = f"{category:<16}"
        for name in metric_names:
            s = stat[name]
            text = "nan" if not s.get("n") else f"{s['mean']:.3f}"
            line += f"{text:>14}"
        print(line)

    print("\n=== threshold suggestion (in-scope only) ===")
    for name, t in thresholds.items():
        if t:
            print(f"{name:<16} mean-2std={t['mean_minus_2std']:<6} p5={t['p5']:<6} "
                  f"recommended={t['recommended']}")

    print(f"\n[baseline] 已保存: {out_path}")


if __name__ == "__main__":
    main()
