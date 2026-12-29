"""Send one streaming chat completion and time it."""

import json
import time
from dataclasses import dataclass

import httpx


class StreamError(Exception):
    """The server accepted the request but the stream was unusable."""


@dataclass(frozen=True)
class RequestResult:
    ttft_s: float
    total_s: float
    output_tokens: int
    # Gaps between content chunks. Servers may pack several tokens into one chunk.
    inter_chunk_s: list[float]
    # As counted by the server, including its chat template. None if it sends no usage data.
    prompt_tokens: int | None = None

    @property
    def inter_token_s(self) -> float | None:
        """Mean time per token after the first, or None if it cannot be measured.

        Uses the token count, so chunks holding several tokens do not distort it.
        """
        decode_s = sum(self.inter_chunk_s)
        if self.output_tokens < 2 or decode_s <= 0:
            return None
        return decode_s / (self.output_tokens - 1)

    @property
    def decode_tokens_per_s(self) -> float | None:
        """Generation speed after the first token, or None if it cannot be measured."""
        return 1 / self.inter_token_s if self.inter_token_s else None


async def stream_chat(
    client: httpx.AsyncClient,
    base_url: str,
    model: str,
    prompt: str,
    max_tokens: int = 64,
    ignore_eos: bool = False,
) -> RequestResult:
    """Raises httpx.HTTPError on transport or status errors, StreamError on a bad stream."""
    body = {
        "model": model,
        "messages": [{"role": "user", "content": prompt}],
        "max_tokens": max_tokens,
        "stream": True,
        "stream_options": {"include_usage": True},
    }
    if ignore_eos:
        # Not part of the OpenAI API, so only sent on request.
        body["ignore_eos"] = True
    arrivals: list[float] = []
    prompt_tokens = None
    usage_tokens = None
    done = False
    start = time.perf_counter()
    async with client.stream("POST", f"{base_url.rstrip('/')}/chat/completions", json=body) as resp:
        resp.raise_for_status()
        async for line in resp.aiter_lines():
            if not line.startswith("data:"):
                continue
            now = time.perf_counter()
            data = line.removeprefix("data:").strip()
            if data == "[DONE]":
                done = True
                break
            try:
                event = json.loads(data)
            except json.JSONDecodeError as exc:
                raise StreamError(f"invalid JSON in stream: {data[:200]}") from exc
            if not isinstance(event, dict):
                raise StreamError(f"unexpected event in stream: {data[:200]}")
            if "error" in event:
                raise StreamError(f"server error in stream: {event['error']}")
            if usage := event.get("usage"):
                prompt_tokens = usage.get("prompt_tokens")
                usage_tokens = usage.get("completion_tokens")
            choices = event.get("choices")
            if choices and (choices[0].get("delta") or {}).get("content"):
                arrivals.append(now)
    total_s = time.perf_counter() - start

    if not done:
        raise StreamError("stream ended before [DONE]")
    if not arrivals:
        raise StreamError("stream contained no content")
    return RequestResult(
        ttft_s=arrivals[0] - start,
        total_s=total_s,
        # Without usage data, assume one token per chunk.
        output_tokens=usage_tokens or len(arrivals),
        inter_chunk_s=[b - a for a, b in zip(arrivals, arrivals[1:], strict=False)],
        prompt_tokens=prompt_tokens,
    )
