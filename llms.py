from langchain_google_genai import ChatGoogleGenerativeAI, GoogleGenerativeAIEmbeddings
from langchain_huggingface import HuggingFacePipeline, HuggingFaceEmbeddings
from transformers import pipeline

from typing import Literal

from dotenv import load_dotenv

load_dotenv()


def init_models(
    chat_model_name: str,
    embedding_model_name: str,
    provider: Literal["google_genai", "huggingface"] = "google_genai",
    **kwargs
):
    if provider == "google_genai":

        chat_model = ChatGoogleGenerativeAI(
            model=chat_model_name, temperature=0  # "gemini-2.0-flash"
        )

        embedding_model = GoogleGenerativeAIEmbeddings(
            model=embedding_model_name,  # "gemini-embedding-001"#
        )
        return chat_model, embedding_model

    elif provider == "huggingface":
        device = kwargs.get("device", "cpu")

        model = pipeline(
            "text-generation",
            model=chat_model_name,  # "local_huggingface_models/google/gemma-3-270m"
            device=device,
        )
        chat_model = HuggingFacePipeline(pipeline=model)

        embedding_model = HuggingFaceEmbeddings(
            model_name=embedding_model_name,  # "local_huggingface_models/BAAI/bge-small-en-v1.5"
            model_kwargs=kwargs.get("model_kwargs", {"device": device}),
            encode_kwargs=kwargs.get("encode_kwargs", {"normalize_embeddings": True}),
        )
        return chat_model, embedding_model

    else:
        raise ValueError("Please provide a valid provider!!")


chat_model, embedding_model = init_models(
    "gemini-2.0-flash", "gemini-embedding-001", provider="google_genai"
)

if __name__ == "__main__":
    # Huggingface models
    
    # chat_model, embedding_model = init_models(
    #     "local_huggingface_models/google/gemma-3-270m",
    #     "local_huggingface_models/BAAI/bge-small-en-v1.5",
    #     provider="huggingface",
    #     device=0,  # Use GPU
    #     model_kwargs={"device": "cuda"},
    #     encode_kwargs={"normalize_embeddings": False}
    # )

    # Test invoke
    try:
        response = chat_model.invoke("Hi")
        print("Chat model is working.", chat_model)
    except Exception as e:
        print("Unable to invoke chat model: ", chat_model)

    try:
        response = embedding_model.embed_query("Hi")
        print("Embedding model is working.", embedding_model)
    except Exception as e:
        print("Unable to invoke embedding model: ", embedding_model)
