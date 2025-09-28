from langchain_google_vertexai import ChatVertexAI, VertexAIEmbeddings

from dotenv import load_dotenv
load_dotenv()


PROJECT_ID = "tss-gen-ai"
LOCATION = "us-central1"

llm = ChatVertexAI(
    model_name="gemini-2.5-pro",
    project=PROJECT_ID,
    location=LOCATION,
    temperation=0.7
)

embedding_model = VertexAIEmbeddings(
    "text-embedding-005"
)

