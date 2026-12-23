import pytest
from ragas import SingleTurnSample
from ragas.metrics import LLMContextRecall

from utils import get_llm_response


@pytest.mark.asyncio
async def test_context_recall(llm_wrapper):
    question = "How many articles are there in the Selenium webdriver python course?"
    context_recall = LLMContextRecall(llm=llm_wrapper)
    responseDict = get_llm_response({"question": question})
    sample = SingleTurnSample(
        user_input=question,
        retrieved_contexts=[doc["page_content"] for doc in responseDict["retrieved_docs"]],
        reference="There are 23 articles in the course."
    )
    score = await context_recall.single_turn_ascore(sample)
    print(f"context_recall = {score}")
    assert score > 0.7
