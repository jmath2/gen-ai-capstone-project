# Document builders.  This module converts:
# - statistical summaries
# - demographic breakdowns
# - time-based trends
# - cross-analysis
# - key insights
# into LangChain `Document` objects that can be embedded into the vector store.
# These documents form the structured portion of the RAG knowledge base.

from typing import Dict, List
from langchain_core.documents import Document

# Convert summary text blocks into LangChain Document objects.
def build_stat_docs(
    summaries: Dict[str, str],
    metadata_overrides: Dict[str, dict] = None,
) -> List[Document]:
   
    docs = []
    metadata_overrides = metadata_overrides or {}

    for key, text in summaries.items():
        metadata = {"category": key}
        if key in metadata_overrides:
            metadata.update(metadata_overrides[key])

        docs.append(Document(page_content=text, metadata=metadata))

    return docs
