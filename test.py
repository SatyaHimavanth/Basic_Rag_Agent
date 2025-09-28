from typing import List
import uuid

from langchain.schema import Document
from langchain_google_alloydb_pg import AlloyDBEngine, AlloyDBVectorStore
from langchain_google_vertexai import VertexAIEmbeddings


PROJECT_ID = "your-gcp-project-id"
REGION = "your-alloy-region"
CLUSTER = "your-cluster-name"
INSTANCE = "your-instance-name"
DATABASE = "your-database-name"
TABLE_NAME = "vector_store"


def create_db_and_table(engine: AlloyDBEngine, table_name: str, vector_size: int):
    """Initialize the vectorstore table (creates if not exists)."""
    engine.init_vectorstore_table(table_name=table_name, vector_size=vector_size)
    print(f"Initialized vectorstore table '{table_name}' with vector size {vector_size}")


def get_vectorstore(
    engine: AlloyDBEngine,
    embedding: VertexAIEmbeddings,
    table_name: str,
    create_if_missing: bool = True,
) -> AlloyDBVectorStore:
    """Return an AlloyDBVectorStore instance."""
    if create_if_missing:
        engine.init_vectorstore_table(table_name=table_name, vector_size=embedding.output_dim)
    store = AlloyDBVectorStore.create(
        engine=engine,
        table_name=table_name,
        embedding_service=embedding,
    )
    return store


def insert_docs(store: AlloyDBVectorStore, docs: List[Document]):
    """Insert documents into the vectorstore."""
    ids = [str(uuid.uuid4()) for _ in docs]
    store.add_documents(docs, ids=ids)
    print(f"Inserted {len(docs)} docs with IDs: {ids}")
    return ids


def delete_docs(store: AlloyDBVectorStore, ids: List[str]):
    """Delete documents by their IDs."""
    store.delete(ids)
    print(f"Deleted docs with IDs: {ids}")


def search_docs(store: AlloyDBVectorStore, query: str, k: int = 3):
    """Similarity search using embeddings."""
    results = store.similarity_search(query, k=k)
    print(f"\nTop {k} results for query='{query}':")
    for idx, doc in enumerate(results, 1):
        print(f"[{idx}] {doc.page_content} | metadata={doc.metadata}")


def run_all():
    # 1. Create engine
    engine = AlloyDBEngine.from_instance(
        project_id=PROJECT_ID,
        region=REGION,
        cluster=CLUSTER,
        instance=INSTANCE,
        database=DATABASE,
    )

    # 2. Create embedding
    embedding = VertexAIEmbeddings(model_name="textembedding-gecko@latest", project=PROJECT_ID)

    # 3. Initialize table
    create_db_and_table(engine, TABLE_NAME, embedding.output_dim)

    # 4. Get vectorstore
    store = get_vectorstore(engine, embedding, TABLE_NAME)

    # 5. Create some test documents
    docs = [
        Document(page_content="LangChain makes working with LLMs easier.", metadata={"topic": "llm"}),
        Document(page_content="Google AlloyDB is a fully-managed PostgreSQL-compatible database.", metadata={"topic": "database"}),
        Document(page_content="VertexAI provides embeddings that power semantic search.", metadata={"topic": "ai"}),
        Document(page_content="FastAPI is a great framework for building web APIs.", metadata={"topic": "python"}),
    ]

    # 6. Insert docs
    ids = insert_docs(store, docs)

    # 7. Search docs
    search_docs(store, "What is AlloyDB?", k=2)
    search_docs(store, "framework for APIs", k=2)

    # 8. Delete one doc
    delete_docs(store, [ids[3]])

    # 9. Search again to verify deletion
    search_docs(store, "framework for APIs", k=2)


if __name__ == "__main__":
    run_all()
