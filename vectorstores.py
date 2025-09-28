from llms import embedding_model
from ingest_docs import load_and_chunk_docs

from langchain_community.docstore.in_memory import InMemoryDocstore
from langchain_community.vectorstores import FAISS
from langchain_chroma import Chroma

from langchain_core.embeddings import Embeddings
from langchain_core.vectorstores import VectorStore
from langchain_core.documents import Document

from typing import Optional, List, Literal

import shutil
import faiss
import os


# === Utility paths ===
BASE_FAISS_DIR = "vectorstores/FAISS_Store"
BASE_CHROMA_DIR = "vectorstores/Chroma_Store"


def init_vectorstore(
    vectorstore_name: str,
    embedding_model: Embeddings,
    store_type: Literal["faiss", "chroma"] = "faiss",
) -> VectorStore:

    os.makedirs(BASE_FAISS_DIR, exist_ok=True)
    os.makedirs(BASE_CHROMA_DIR, exist_ok=True)

    if store_type.lower() == "faiss":
        embedding_dim = len(embedding_model.embed_query("hello world"))
        index = faiss.IndexFlatL2(embedding_dim)

        return FAISS(
            embedding_function=embedding_model,
            index=index,
            docstore=InMemoryDocstore(),
            index_to_docstore_id={},
        )

    elif store_type.lower() == "chroma":
        persist_dir = os.path.join(BASE_CHROMA_DIR, vectorstore_name)
        return Chroma(
            collection_name=vectorstore_name,
            embedding_function=embedding_model,
            persist_directory=persist_dir,
        )

    else:
        raise ValueError(
            f"Unsupported store_type: {store_type}. Use 'faiss' or 'chroma'."
        )


def load_vectorstore(
    vectorstore_name: str,
    embedding_model: Embeddings,
    store_type: Literal["faiss", "chroma"] = "faiss",
) -> Optional[VectorStore]:

    if store_type.lower() == "faiss":
        store_path = os.path.join(BASE_FAISS_DIR, vectorstore_name)
        if not os.path.exists(store_path):
            print("Created a new vector store.")
            return init_vectorstore(
                vectorstore_name, embedding_model, store_type="faiss"
            )
        return FAISS.load_local(
            store_path, embeddings=embedding_model, allow_dangerous_deserialization=True
        )

    elif store_type.lower() == "chroma":
        persist_dir = os.path.join(BASE_CHROMA_DIR, vectorstore_name)
        if not os.path.exists(persist_dir):
            return init_vectorstore(
                vectorstore_name, embedding_model, store_type="chroma"
            )
        return Chroma(
            collection_name=vectorstore_name,
            embedding_function=embedding_model,
            persist_directory=persist_dir,
        )

    else:
        raise ValueError(
            f"Unsupported store_type: {store_type}. Use 'faiss' or 'chroma'."
        )


def save_vectorstore(
    vectorstore: VectorStore, vectorstore_name: str, override: bool = False
) -> None:

    save_path = ""
    if isinstance(vectorstore, FAISS):
        save_path = os.path.join(BASE_FAISS_DIR, vectorstore_name)
        if os.path.exists(save_path):
            if not override:
                choice = (
                    input(
                        f"FAISS store '{save_path}' already exists. Override? (y/n): "
                    )
                    .strip()
                    .lower()
                )
                if choice != "y":
                    print("Save cancelled.")
                    return
                shutil.rmtree(save_path)
        os.makedirs(save_path, exist_ok=True)
        vectorstore.save_local(save_path)

    elif isinstance(vectorstore, Chroma):
        save_path = os.path.join(BASE_CHROMA_DIR, vectorstore_name)
        print("Auto save enabled for Chroma DB.")

    else:
        raise ValueError(f"Unsupported vectorstore type: {type(vectorstore)}")

    print(f"Vectorstore saved at {save_path}")


def ingest_documents(vectorstore: VectorStore, documents: List[Document]) -> VectorStore:
    if not documents:
        print("No documents to ingest.")
        return

    vectorstore.add_documents(documents)
    print(f"Ingested {len(documents)} documents into {type(vectorstore).__name__}")
    return vectorstore


if __name__ == "__main__":
    docs = load_and_chunk_docs()
    vector_store_name = "a2a_registry"
    vector_store = load_vectorstore(vector_store_name, embedding_model, "chroma")
    vector_store = ingest_documents(vector_store, docs)
    save_vectorstore(vector_store, vector_store_name)
