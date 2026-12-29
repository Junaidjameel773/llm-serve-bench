"""Closed-loop load: keep a fixed number of requests in flight until all are done."""

import asyncio
import time
from dataclasses import dataclass

import httpx

from llm_serve_bench.client import RequestResult, StreamError, stream_chat


@dataclass(frozen=True)
class RequestError:
    type: str
    message: str


@dataclass(frozen=True)
class LoadResult:
    # One entry per request, in completion order.
    outcomes: list[RequestResult | RequestError]
    duration_s: float

    @property
    def successes(self) -> list[RequestResult]:
        return [o for o in self.outcomes if isinstance(o, RequestResult)]

    @property
    def errors(self) -> list[RequestError]:
        return [o for o in self.outcomes if isinstance(o, RequestError)]


async def run_load(
    base_url: str,
    model: str,
    prompts: list[str],
    *,
    concurrency: int,
    max_tokens: int = 64,
    ignore_eos: bool = False,
    timeout_s: float = 60.0,
    headers: dict[str, str] | None = None,
) -> LoadResult:
    """Send one request per prompt with `concurrency` in flight. Failed requests are recorded.

    Raises httpx.InvalidURL if the base URL cannot be parsed.
    """
    outcomes: list[RequestResult | RequestError] = []
    pending = iter(prompts)

    async def worker(client: httpx.AsyncClient) -> None:
        for prompt in pending:
            try:
                outcome = await stream_chat(client, base_url, model, prompt, max_tokens, ignore_eos)
            except httpx.HTTPStatusError as exc:
                response = exc.response
                outcome = RequestError(f"HTTP {response.status_code}", response.reason_phrase)
            except (httpx.HTTPError, StreamError) as exc:
                # Timeouts have an empty message.
                outcome = RequestError(type(exc).__name__, str(exc) or repr(exc))
            outcomes.append(outcome)

    # The default pool allows 100 connections, which would silently cap concurrency.
    limits = httpx.Limits(max_connections=None)
    async with httpx.AsyncClient(headers=headers, timeout=timeout_s, limits=limits) as client:
        start = time.perf_counter()
        await asyncio.gather(*(worker(client) for _ in range(min(concurrency, len(prompts)))))
        duration_s = time.perf_counter() - start
    return LoadResult(outcomes, duration_s)
