# This module loads domain knowledge PDFs, splits them into chunks, and returns LangChain Document objects with metadata indicating their source.

from pathlib import Path
from typing import List

from langchain_community.document_loaders import PyPDFLoader
from langchain_text_splitters import RecursiveCharacterTextSplitter
from langchain_core.documents import Document

# Load and chunk all PDF files in a folder.
def load_pdf_docs(
    folder: str = ".",
    chunk_size: int = 800,
    chunk_overlap: int = 100,
) -> List[Document]:
   
    splitter = RecursiveCharacterTextSplitter(
        chunk_size=chunk_size,
        chunk_overlap=chunk_overlap,
        separators=["\n\n", "\n", ". ", " ", ""],
    )

    pdf_docs = []
    folder_path = Path(folder)

    for pdf_path in sorted(folder_path.glob("*.pdf")):
        try:
            loader = PyPDFLoader(str(pdf_path))
            pages = loader.load()
            chunks = splitter.split_documents(pages)

            for chunk in chunks:
                chunk.metadata["source_type"] = "pdf"
                chunk.metadata["source_file"] = pdf_path.name

            pdf_docs.extend(chunks)

        except Exception:
            # Skip unreadable PDFs
            continue

    return pdf_docs
