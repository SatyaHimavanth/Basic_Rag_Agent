import os
from pathlib import Path
from typing import List

from langchain_community.document_loaders import (
    TextLoader,
    PyPDFLoader,
    Docx2txtLoader,
    CSVLoader,
    UnstructuredExcelLoader,
    JSONLoader,
)
from langchain.text_splitter import RecursiveCharacterTextSplitter
from langchain_core.documents import Document


def load_and_chunk_docs(
    docs_dir: str = "docs",
    chunk_size: int = 1000,
    chunk_overlap: int = 100,
) -> List[Document]:

    loaders = []

    if not os.path.exists(docs_dir):
        raise FileNotFoundError(f"Docs directory not found: {docs_dir}")

    for file_name in os.listdir(docs_dir):
        file_path = os.path.join(docs_dir, file_name)

        if file_path.endswith(".txt"):
            loaders.append(TextLoader(str(file_path)))

        elif file_path.endswith(".pdf"):
            loaders.append(PyPDFLoader(str(file_path)))

        elif file_path.endswith(".docx"):
            loaders.append(Docx2txtLoader(str(file_path)))

        elif file_path.endswith(".csv"):
            loaders.append(CSVLoader(str(file_path)))

        elif file_path.endswith(".xls") or file_path.endswith(".xlsx"):
            loaders.append(UnstructuredExcelLoader(str(file_path)))
        else:
            print(f"Skipping unsupported file: {file_path}")

    raw_documents = []
    for loader in loaders:
        try:
            raw_documents.extend(loader.load())
        except Exception as e:
            print(f"Failed to load {loader}: {e}")

    splitter = RecursiveCharacterTextSplitter(
        chunk_size=chunk_size,
        chunk_overlap=chunk_overlap,
    )
    documents = splitter.split_documents(raw_documents)

    print(f"Loaded {len(raw_documents)} raw docs → {len(documents)} chunks")
    return documents
