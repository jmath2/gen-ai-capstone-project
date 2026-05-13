# Vector store utilities.  This module builds a FAISS vector store from LangChain Document objects.

from typing import List
from langchain_core.documents import Document
from langchain_community.vectorstores import FAISS
from langchain_openai import OpenAIEmbeddings

# Build a FAISS vector store from a list of documents.
def build_faiss_vectorstore(
    documents: List[Document],
    embeddings: OpenAIEmbeddings,
) -> FAISS:
   
    return FAISS.from_documents(documents=documents, embedding=embeddings)
