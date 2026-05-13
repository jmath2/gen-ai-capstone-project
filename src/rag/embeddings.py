# Embedding model utilities.  This module initializes the OpenAI embedding model used to encode all 
# knowledge base documents before inserting them into the FAISS vector store.

from typing import Optional
from langchain_openai import OpenAIEmbeddings


def get_embedding_model(model_name: str = "text-embedding-3-small") -> OpenAIEmbeddings:
 
    return OpenAIEmbeddings(model=model_name)
