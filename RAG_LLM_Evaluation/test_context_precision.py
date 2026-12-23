import pytest
from ragas import SingleTurnSample
from ragas.metrics import LLMContextPrecisionWithoutReference

from utils import get_llm_response


@pytest.mark.asyncio
async def test_context_precision(llm_wrapper):
    context_precision = LLMContextPrecisionWithoutReference(llm=llm_wrapper)
    question = "How many articles are there in the Selenium webdriver python course?"
    responseDict = get_llm_response({"question": question})
    print(responseDict)
    sample = SingleTurnSample(
        user_input=question,
        response=responseDict["answer"],
        retrieved_contexts=[doc["page_content"] for doc in responseDict["retrieved_docs"]]
    )
    score = await context_precision.single_turn_ascore(sample)
    print(f"context_precision = {score}")
    assert score > 0.8
