from fastapi import FastAPI, HTTPException
from datetime import datetime, timezone
import uuid
from .schemas import HealthResponse, ChatRequest, ChatResponse, Message

app = FastAPI(title="FastAPI Chat", version="1.0.0")


@app.get("/")
def root():
    return {"message": "Hello from FastAPI!"}


@app.get("/health", response_model=HealthResponse, tags=["System"])
async def health_check() -> HealthResponse:
    response = {
        "status": "ok",
        "timestamp": datetime.now(timezone.utc),
        "version": app.version,
    }
    return HealthResponse(**response)


@app.post("/chat", response_model=ChatResponse, tags=["Chat"])
async def chat(payload: ChatRequest) -> ChatResponse:
    last_message = payload.messages[-1]
    if last_message.role != "user":
        raise HTTPException(
            status_code=400,
            detail="The last message in `messages` must have role 'user'.",
        )

    assistant_reply = Message(role="assistant", content=f"Echo ({last_message.content})")

    prompt_tokens = sum(len(message.content.split()) for message in payload.messages)
    completion_tokens = len(assistant_reply.content.split())

    return ChatResponse(
        session_id=payload.session_id or str(uuid.uuid4()),
        reply=assistant_reply,
        input_tokens=prompt_tokens,
        output_tokens=completion_tokens,
    )
