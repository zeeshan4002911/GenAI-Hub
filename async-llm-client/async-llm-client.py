import os, time, random
from typing import Any, Sequence
from datetime import datetime, timezone
from email.utils import parsedate_to_datetime
import asyncio
import httpx
from dotenv import load_dotenv

load_dotenv()


from schemas import RetryConfig, LLMResult

RETRYABLE_STATUS_CODES = frozenset({408, 429, 500, 502, 503, 504})
RETRYABLE_EXCEPTIONS = (
    httpx.TimeoutException,
    httpx.ConnectError,
    httpx.RemoteProtocolError,
)


class AsycLLMClient:
    def __init__(
        self,
        base_url: str,
        api_key: str,
        model: str,
        *,
        max_concurrent: int = 10,
        attempt_timeout: float = 30.0,
        connect_timeout: float = 5.0,
        retry: RetryConfig | None = None,
    ):
        self.base_url = base_url.rstrip("/")
        self.api_key = api_key
        self.model = model
        self.attempt_timeout = attempt_timeout
        self.retry = retry or RetryConfig()
        self._semaphore = asyncio.Semaphore(max_concurrent)
        self._timeout = httpx.Timeout(timeout=attempt_timeout, connect=connect_timeout)
        self.client: httpx.AsyncClient | None = None

    async def __aenter__(self):
        self.client = httpx.AsyncClient(
            base_url=self.base_url,
            timeout=self._timeout,
            limits=httpx.Limits(
                max_connections=max(20, self._semaphore._value * 2),
                max_keepalive_connections=max(10, self._semaphore._value),
            ),
            headers={
                "Authorization": f"Bearer {self.api_key}",
                "Content-Type": "application/json",
            },
        )
        return self

    async def __aexit__(self, exc_type, exc, tb):
        if self.client is not None:
            await self.client.aclose()
            self.client = None

    def _ensure_client(self) -> httpx.AsyncClient:
        if self.client is None:
            raise RuntimeError(
                "AsycLLMClient must be used inside an 'async with' block."
            )
        return self.client

    def _compute_backoff(
        self, attempt_index: int, response: httpx.Response | None = None
    ) -> float:
        if response is not None and "Retry-After" in response.headers:
            # Handling Server sent retry after header
            retry_after = response.headers["Retry-After"].strip()
            try:
                # Handles format Retry-After: 5 or Retry-After: 2.5
                return min(max(float(retry_after), 0.0), self.retry.max_delay)
            except ValueError:
                try:
                    # Handles format Retry-After: Wed, 21 Oct 2015 07:28:00 GMT
                    dt = parsedate_to_datetime(retry_after)
                    if dt.tzinfo is None:
                        dt = dt.replace(tzinfo=timezone.utc)
                    delta = (dt - datetime.now(timezone.utc)).total_seconds()
                    if delta > 0:
                        return min(delta, self.retry.max_delay)
                except (TypeError, ValueError):
                    pass

        exp_delay = self.retry.base_delay * (2**attempt_index)
        capped = min(exp_delay, self.retry.max_delay)
        if self.retry.jitter:
            # Adding random delay to prevent thundering herd problem
            return random.uniform(0.0, capped)
        return capped

    async def _post_with_retry(
        self, path: str, payload: dict[str, Any]
    ) -> tuple[dict[str, Any], int]:
        client = self._ensure_client()
        max_attempts = max(1, self.retry.max_retries + 1)
        last_error: Exception | None = None

        for attempt_idx in range(max_attempts):
            attempts_used = attempt_idx + 1
            try:
                async with self._semaphore:
                    response = await asyncio.wait_for(
                        client.post(path, json=payload),
                        timeout=self.attempt_timeout,
                    )

                if response.status_code in RETRYABLE_STATUS_CODES:
                    last_error = httpx.HTTPStatusError(
                        f"Retryable status {response.status_code}",
                        request=response.request,
                        response=response,
                    )
                    if attempt_idx < max_attempts - 1:
                        delay = self._compute_backoff(attempt_idx, response)
                        await asyncio.sleep(delay)
                        continue
                    response.raise_for_status()

                response.raise_for_status()
                return response.json(), attempts_used

            except RETRYABLE_EXCEPTIONS as exc:
                last_error = exc
            except asyncio.TimeoutError:
                last_error = httpx.ReadTimeout(
                    f"Attempt {attempts_used} timed out after {self.attempt_timeout}s"
                )
            except httpx.HTTPStatusError as exc:
                if exc.response.status_code not in RETRYABLE_STATUS_CODES:
                    raise httpx.HTTPStatusError(
                        str(exc),
                        request=exc.request,
                        response=exc.response,
                    ) from None
                last_error = exc

            if attempt_idx < max_attempts - 1:
                delay = self._compute_backoff(attempt_idx)
                await asyncio.sleep(delay)

        assert last_error is not None
        raise last_error

    async def complete(
        self,
        prompt: str,
        *,
        system_prompt: str | None = None,
        temperature: float = 0.7,
        max_tokens: int | None = None,
        path: str = "/v1/chat/completions",
    ) -> LLMResult:
        start = time.perf_counter()
        messages: list[dict[str, str]] = []
        if system_prompt:
            messages.append({"role": "system", "content": system_prompt})
        messages.append({"role": "user", "content": prompt})

        payload: dict[str, Any] = {
            "model": self.model,
            "messages": messages,
            "temperature": temperature,
        }
        if max_tokens is not None:
            payload["max_tokens"] = max_tokens

        attempts = 0
        try:
            data, attempts = await self._post_with_retry(path, payload)
            choices = data.get("choices") or []
            content: str | None = None
            if choices:
                message = choices[0].get("message") or {}
                content = message.get("content")

            return LLMResult(
                prompt=prompt,
                content=content,
                error=None,
                attempts=attempts,
                elapsed_s=round(time.perf_counter() - start, 4),
            )
        except Exception as exc:
            max_attempts = max(1, self.retry.max_retries + 1)
            return LLMResult(
                prompt=prompt,
                content=None,
                error=f"{type(exc).__name__}: {exc}",
                attempts=attempts or max_attempts,
                elapsed_s=round(time.perf_counter() - start, 4),
            )

    async def complete_many(
        self,
        prompts: Sequence[str],
        *,
        system_prompt: str | None = None,
        temperature: float = 0.7,
        max_tokens: int | None = None,
    ) -> list[LLMResult]:
        tasks = [
            asyncio.create_task(
                self.complete(
                    prompt,
                    system_prompt=system_prompt,
                    temperature=temperature,
                    max_tokens=max_tokens,
                )
            )
            for prompt in prompts
        ]
        return await asyncio.gather(*tasks)


async def main() -> None:
    PROMPT_NUMBERS = 10
    MAX_CONCURRENT = 5
    ATTEMPT_TIMEOUT = 60
    retry_cfg = RetryConfig(max_retries=3, base_delay=0.5, max_delay=8.0, jitter=True)
    prompts = [f"Summarize point #{i} in one sentence." for i in range(PROMPT_NUMBERS)]
    
    if not os.environ.get("BASE_URL") or os.environ.get("BASE_URL") == "":
        raise Exception("BASE_URL is required as env variables")
    if not os.environ.get("API_KEY") or os.environ.get("API_KEY") == "":
        raise Exception("API_KEY is required as env variables")
    if not os.environ.get("MODEL_NAME") or os.environ.get("MODEL_NAME") == "":
        raise Exception("MODEL_NAME is required as env variables")

    async with AsycLLMClient(
        base_url=os.environ.get("BASE_URL"),
        api_key=os.environ.get("API_KEY"),
        model=os.environ.get("MODEL_NAME"),
        max_concurrent=MAX_CONCURRENT,
        attempt_timeout=ATTEMPT_TIMEOUT,
        retry=retry_cfg,
    ) as client:
        responses = await client.complete_many(prompts, temperature=0.2)
        for idx, res in enumerate(responses):
            print(f"[{idx}] ({res.elapsed_s:.2f}s): {res.content}")
            print(
                f"[{idx}] ({res.elapsed_s:.2f}s): Prompt:{res.prompt} \n Retry Attemp: {res.attempts} \n\
                Error: {res.error}"
            )


if __name__ == "__main__":
    asyncio.run(main())
