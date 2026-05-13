# This module implements an LLM-as-judge system using GPT-4o to evaluate InsightForge's answers against ground-truth responses.

from typing import Dict, List
from langchain_core.prompts import PromptTemplate
from langchain_openai import ChatOpenAI
from langchain_core.output_parsers import StrOutputParser


EVALUATION_TEMPLATE = """You are a specialized AI evaluation engine tasked with scoring the accuracy and clarity of a Business Intelligence assistant’s output.

Question        : {query}
Ground Truth    : {answer}
Predicted Answer: {result}

Does the predicted answer match the factual content of the ground truth?
Answer with CORRECT or INCORRECT, then provide a brief rationale.
"""

# Build the evaluation chain using GPT-4o.
def build_evaluator():
    eval_prompt = PromptTemplate.from_template(EVALUATION_TEMPLATE)
    eval_llm = ChatOpenAI(model="gpt-4o", temperature=0)
    return eval_prompt | eval_llm | StrOutputParser()

# Run predictions and evaluate them using the LLM judge.
def evaluate_predictions(
    evaluator,
    gt_examples: List[Dict[str, str]],
    rag_chain,
) -> List[Dict[str, str]]:
   
    results = []

    for ex in gt_examples:
        predicted = rag_chain.invoke(
            {"question": ex["query"], "chat_history": []}
        )

        grade = evaluator.invoke(
            {
                "query": ex["query"],
                "answer": ex["answer"],
                "result": predicted,
            }
        )

        results.append(
            {
                "query": ex["query"],
                "predicted": predicted,
                "grade": grade,
            }
        )

    return results
