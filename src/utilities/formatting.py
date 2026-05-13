# Formatting utilities.  This module contains small helpers for text formatting, context assembly,
# and other reusable utilities used across the RAG pipeline.

from langchain_core.documents import Document
from typing import List

# Join multiple LangChain Document objects into a single context string.
def join_documents(docs: List[Document]) -> str:

    return "\n\n".join(doc.page_content for doc in docs)
