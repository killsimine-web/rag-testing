import pytest
from ragas import SingleTurnSample, EvaluationDataset, evaluate
from ragas.metrics import ResponseRelevancy

from utils import load_test_data, get_llm_response

# 原仓库在这一行硬编码了 RAGAS_APP_TOKEN，属于泄露的密钥，已删除；需要时从环境变量读取


@pytest.mark.parametrize("getData",
                         load_test_data("test_response_relevancy_factual_correctness.json"), indirect=True)
def test_response_relevancy(llm_wrapper, embeddings_wrapper, getData):
    # strictness 默认 3，会让裁判模型一次生成 3 个问题（OpenAI 的 n=3 参数），
    # 很多兼容接口不支持 n>1，会报 "n must be 1"，所以这里设成 1
    metric = ResponseRelevancy(llm=llm_wrapper, embeddings=embeddings_wrapper, strictness=1)

    eval_dataset = EvaluationDataset([getData])
    results = evaluate(dataset=eval_dataset, metrics=[metric])
    print(results)
    score = float(results["answer_relevancy"][0])
    print(f"answer_relevancy = {score}")
    # FactualCorrectness 需要 reference 且对裁判模型要求高，原仓库自己也把它注释掉了，这里只断言相关性
    assert score >= 0.8


@pytest.fixture
def getData(request):
    test_data = request.param
    responseDict = get_llm_response(test_data)
    sample = SingleTurnSample(
        user_input=test_data["question"],
        response=responseDict["answer"],
        retrieved_contexts=[doc["page_content"] for doc in responseDict.get("retrieved_docs")],
        reference=test_data["reference"]

    )
    return sample
