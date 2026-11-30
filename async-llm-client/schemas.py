from pydantic import BaseModel


class RetryConfig(BaseModel):
    max_retries: int = 3
    base_delay: float = 1.0
    max_delay: float = 30.0
    jitter: bool = True


class LLMResult(BaseModel):
    prompt: str
    content: str | None
    error: str | None = None
    attempts: int = 0
    elapsed_s: float = 0.0
