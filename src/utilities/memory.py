# Memory utilities.  This module converts Streamlit session chat history into LangChain
# HumanMessage / AIMessage objects so the RAG chain can maintain conversation context across turns.

from typing import List, Tuple
from langchain_core.messages import HumanMessage, AIMessage

# Convert Streamlit-style chat history into LangChain message objects.
def build_langchain_history(
    history: List[Tuple[str, str]]
) -> List[HumanMessage | AIMessage]:
   
    lc_history = []

    for role, msg in history:
        if role == "user":
            lc_history.append(HumanMessage(content=msg))
        else:
            lc_history.append(AIMessage(content=msg))

    return lc_history
