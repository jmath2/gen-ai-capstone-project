# RAG chain assembly.  This module ties together:
# - embeddings
# - vector store
# - retriever
# - prompt template
# - LCEL chain
# It exposes a single function: `build_rag_system()`, which returns the fully initialized RAG pipeline ready for use in Streamlit.

from typing import Tuple, Dict, List

from langchain_core.runnables import RunnablePassthrough
from langchain_core.output_parsers import StrOutputParser
from langchain_core.messages import HumanMessage, AIMessage
from langchain_openai import ChatOpenAI

from src.rag.embeddings import get_embedding_model
from src.rag.vector_store import build_faiss_vectorstore
from src.rag.retriever import build_retriever
from src.rag.prompts import build_prompt_template

from src.statistics.aggregations import compute_core_aggregations, compute_key_insights
from src.statistics.summaries import (
    build_overall_review,
    build_product_review,
    build_region_review,
    build_temporal_review,
    build_demographics_review
)

from src.knowledge.build_docs import build_stat_docs
from src.knowledge.pdf_loader import load_pdf_docs
from src.knowledge.combine import combine_docs

# Build the full RAG system
def build_rag_system(
    df,
    api_key: str,
) -> Tuple:
    
    # Set API key
    import os
    os.environ["OPENAI_API_KEY"] = api_key

    # ───────────────────────────────────────────────────────────────
    # 1. Compute stats + insights
    # ───────────────────────────────────────────────────────────────
    stats = compute_core_aggregations(df)
    insights = compute_key_insights(stats, df)

    # ───────────────────────────────────────────────────────────────
    # 2. Build structured summaries
    # ───────────────────────────────────────────────────────────────
    summaries = {
        "overall": build_overall_review(df, insights),
        "product": build_product_review(stats["product_stats"]),
        "regional": build_region_review(stats["region_stats"]),
        "temporal": build_temporal_review(
            stats["yearly_stats"],
            stats["quarterly_stats"],
            stats["monthly_stats"],
        ),
        "demographics": build_demographics_review(
            stats["age_stats"],
            stats["gender_stats"],
        ),
    }

    stat_docs = build_stat_docs(summaries)

    # ───────────────────────────────────────────────────────────────
    # 3. Load PDF domain knowledge
    # ───────────────────────────────────────────────────────────────
    pdf_docs = load_pdf_docs(".")

    # ───────────────────────────────────────────────────────────────
    # 4. Combine all documents
    # ───────────────────────────────────────────────────────────────
    all_docs = combine_docs(stat_docs, pdf_docs)

    # ───────────────────────────────────────────────────────────────
    # 5. Build embeddings + vector store + retriever
    # ───────────────────────────────────────────────────────────────
    embeddings = get_embedding_model()
    vectorstore = build_faiss_vectorstore(all_docs, embeddings)
    retriever = build_retriever(vectorstore)

    # ───────────────────────────────────────────────────────────────
    # 6. Build prompt + LLM + LCEL chain
    # ───────────────────────────────────────────────────────────────
    prompt = build_prompt_template()

    def format_docs(docs):
        return "\n\n".join(doc.page_content for doc in docs)

    llm = ChatOpenAI(model="gpt-4o", temperature=0.1, max_tokens=1500)

    rag_chain = (
        RunnablePassthrough.assign(
            context=lambda x: format_docs(retriever.invoke(x["question"]))
        )
        | prompt
        | llm
        | StrOutputParser()
    )

    return (
        rag_chain,
        stats["product_stats"],
        stats["region_stats"],
        stats["age_stats"],
        stats["gender_stats"],
        stats["monthly_stats"],
        stats["quarterly_stats"],
    )
