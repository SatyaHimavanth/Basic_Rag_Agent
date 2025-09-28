from llms import embedding_model

from langchain_core.tools import tool
from vectorstores import load_vectorstore
from langgraph.prebuilt import create_react_agent


vector_store = load_vectorstore("a2a_registry", embedding_model)


@tool(response_format="content_and_artifact")
def retrieve_context(query: str):
    """Retrieve information to help answer a query."""
    retrieved_docs = vector_store.similarity_search(query, k=2)
    serialized = "\n\n".join(
        (f"Source: {doc.metadata}\nContent: {doc.page_content}")
        for doc in retrieved_docs
    )
    return serialized, retrieved_docs


rag_agent = create_react_agent(
                model="google_genai:gemini-2.0-flash",
                tools=[retrieve_context],
                prompt="You are a rag agent. search for the solution in vectorstore and respond appropriately."
            )


if __name__ == "__main__":
    inputs = {"messages": [{"role": "user", "content": "what is a2a-registry?"}]}

    # response = rag_agent.invoke(inputs)
    # print(response["messages"][-1].content)

    for chunk in rag_agent.stream(inputs):
        print(chunk)