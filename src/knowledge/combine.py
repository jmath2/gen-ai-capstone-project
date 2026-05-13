# This module combines:
# - structured statistical documents
# - domain PDF chunks
# into a single list of LangChain Document objects ready for embedding.


from typing import List
from langchain_core.documents import Document

#  Combine structured documents and PDF chunks into the knowledge base.
def combine_docs(
    stat_docs: List[Document],
    pdf_docs: List[Document],
) -> List[Document]:
    
    return stat_docs + pdf_docs
