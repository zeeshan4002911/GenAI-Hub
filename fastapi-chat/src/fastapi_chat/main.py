import os, uuid
from fastapi import FastAPI, HTTPException
from datetime import datetime, timezone
from huggingface_hub import AsyncInferenceClient
from huggingface_hub.errors import HfHubHTTPError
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


os.environ["HF_INFERENCE_ACCESS_TOKEN"] = os.environ.get("HF_INFERENCE_ACCESS_TOKEN", "")
if (
    not os.environ["HF_INFERENCE_ACCESS_TOKEN"]
    or os.environ["HF_INFERENCE_ACCESS_TOKEN"] == ""
):
    raise Exception("HF_INFERENCE_ACCESS_TOKEN is required as env variable")

# Official Hugging Face async client
hf_client = AsyncInferenceClient(api_key=os.environ.get("HF_INFERENCE_ACCESS_TOKEN"))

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
        completion = await hf_client.chat.completions.create(
            messages=formatted_messages,
            model=DEFAULT_MODEL,
            temperature=payload.temperature,
        )

    except HfHubHTTPError as exce:
        print(exec)
        status_code = exce.response.status_code if exec.response is not None else 502
        raise HTTPException(
            status_code=status_code, detail=f"Hugging Face error: {exce}"
        ) from exec

    assistant_reply = Message(
        role="assistant", content=completion.choices[0].message.content or ""
    )

    # Token from hugging face response
    prompt_tokens = completion_tokens = total_tokens = 0
    if completion.usage:
        prompt_tokens = completion.usage.prompt_tokens
        completion_tokens = completion.usage.completion_tokens
        total_tokens = completion.usage.total_tokens

    return ChatResponse(
        session_id=payload.session_id or str(uuid.uuid4()),
        reply=assistant_reply,
        input_tokens=prompt_tokens,
        output_tokens=completion_tokens,
        total_tokens=total_tokens,
    )
