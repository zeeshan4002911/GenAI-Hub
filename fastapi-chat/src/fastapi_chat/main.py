import os, uuid
from fastapi import FastAPI, HTTPException
from datetime import datetime, timezone
import openai
from openai import AsyncOpenAI
from dotenv import load_dotenv

load_dotenv()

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


if (
    not os.environ.get("INFERENCE_ENDPOINT")
    or os.environ.get("INFERENCE_ENDPOINT") == ""
):
    raise Exception("INFERENCE_ENDPOINT is required as env variable")
if (
    not os.environ.get("INFERENCE_ACCESS_TOKEN")
    or os.environ.get("INFERENCE_ACCESS_TOKEN") == ""
):
    raise Exception("INFERENCE_ACCESS_TOKEN is required as env variable")


llm_client = AsyncOpenAI(
    base_url=os.environ.get("INFERENCE_ENDPOINT"),
    api_key=os.environ.get("INFERENCE_ACCESS_TOKEN"),
)

DEFAULT_MODEL = "Qwen/Qwen3.8-27B"
SYSTEM_PROMPT = "You are a helpful, concise assistant."


@app.post("/chat", response_model=ChatResponse, tags=["Chat"])
async def chat(payload: ChatRequest) -> ChatResponse:
    last_message = payload.messages[-1]
    if last_message.role != "user":
        raise HTTPException(
            status_code=400,
            detail="The last message in `messages` must have role 'user'.",
        )

    # Prepend server system prompt if the client didn't include one
    formatted_messages = [m.model_dump() for m in payload.messages]
    if formatted_messages[0]["role"] != "system":
        formatted_messages.insert(0, {"role": "system", "content": SYSTEM_PROMPT})

    try:
        response = await llm_client.chat.completions.create(
            messages=formatted_messages,
            model=DEFAULT_MODEL,
            temperature=payload.temperature,
        )

    except openai.APIError as e:
        print(exec)
        status_code = getattr(e, "status_code", 500)
        raise HTTPException(
            status_code=status_code, detail=f"LLM API error: {e.message}"
        )

    assistant_reply = Message(
        role="assistant", content=response.choices[0].message.content or ""
    )

    prompt_tokens = completion_tokens = total_tokens = 0
    if response.usage:
        prompt_tokens = response.usage.prompt_tokens
        completion_tokens = response.usage.completion_tokens
        total_tokens = response.usage.total_tokens

    return ChatResponse(
        session_id=payload.session_id or str(uuid.uuid4()),
        reply=assistant_reply,
        input_tokens=prompt_tokens,
        output_tokens=completion_tokens,
        total_tokens=total_tokens,
    )
