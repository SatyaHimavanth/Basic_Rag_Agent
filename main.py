from agent import rag_agent

from fastapi import FastAPI, Request
from fastapi.responses import JSONResponse, StreamingResponse
from typing import List, Dict, Any
from pydantic import BaseModel
import json


class Message(BaseModel):
    role: str
    content: str

class ChatInput(BaseModel):
    messages: List[Message]


app = FastAPI(title="RAG Agent API")

@app.get("/")
async def home():
    return "RAG Agent"


@app.post("/chat")
async def chat_endpoint(request: ChatInput):
    input_message = request.model_dump()
    try:
        response = rag_agent.invoke(input_message)
        content = response["messages"][-1].content
        return JSONResponse({
            "role": "ai",
            "content": content
            })
    except Exception as e:
        return JSONResponse({"error": str(e)}, status_code=500)


@app.post("/stream")
async def stream_endpoint(request: ChatInput):
    
    async def event_generator(data: Dict[str, Any]):
        try:
            yield json.dumps({"event": "start", "content": ""})
            for chunk in rag_agent.stream(data):
                if "agent" in chunk:
                    yield json.dumps({
                        "role": "assistant",
                        "content": chunk["agent"]["messages"][-1].content
                    })
        except Exception as e:
            yield json.dumps({"event": "error", "content": e})
        finally:
            yield json.dumps({"event": "end", "content": ""})


    input_message = request.model_dump()
    return StreamingResponse(
        event_generator(input_message),
        media_type="text/event-stream"
    )


# Example startup
if __name__ == "__main__":
    import uvicorn
    uvicorn.run(app, host="0.0.0.0", port=8000)
