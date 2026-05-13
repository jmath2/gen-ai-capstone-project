# Retriever utilities for InsightForge.  This module converts a FAISS vector store into a similarity-based retriever.

from langchain_community.vectorstores import FAISS

# Create a similarity retriever from a FAISS vector store.
def build_retriever(
    vectorstore: FAISS,
    k: int = 4,
):
 
    return vectorstore.as_retriever(
        search_type="similarity",
        search_kwargs={"k": k},
    )
