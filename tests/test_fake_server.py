"""Checks of the fake server itself, since other tests rely on its timings and counters."""

import asyncio

import httpx
import pytest

from llm_serve_bench.client import StreamError, stream_chat


def send(server, count=1, max_tokens=64, timeout=5.0):
    """Send count requests at once and return a result or an exception for each."""

    async def go():
        async with httpx.AsyncClient(timeout=timeout) as client:
            requests = [
                stream_chat(client, server.url, "fake", "hi", max_tokens) for _ in range(count)
            ]
            return await asyncio.gather(*requests, return_exceptions=True)

    return asyncio.run(go())


def test_timings_and_token_count_are_configurable(fake_llm):
    fake_llm.tokens = 3
    fake_llm.first_delay_s = 0.2
    fake_llm.token_delay_s = 0.1
    [result] = send(fake_llm)
    assert result.output_tokens == 3
    assert result.ttft_s >= 0.2
    # Compare the total, because a late first chunk shortens the first gap.
    assert result.total_s >= 0.4


@pytest.mark.parametrize(("max_tokens", "expected"), [(2, 2), (5, 5), (50, 5)])
def test_max_tokens_caps_the_token_count(fake_llm, max_tokens, expected):
    [result] = send(fake_llm, max_tokens=max_tokens)
    assert result.output_tokens == expected


def test_failures_apply_one_per_request_then_stop(fake_llm):
    fake_llm.failures = ["http-429", None]
    outcomes = [send(fake_llm)[0] for _ in range(3)]
    assert [isinstance(o, Exception) for o in outcomes] == [True, False, False]
    assert outcomes[0].response.status_code == 429


def test_records_highest_number_in_flight(fake_llm):
    fake_llm.first_delay_s = 0.3
    send(fake_llm, count=4)
    assert fake_llm.max_in_flight == 4
    assert fake_llm.in_flight == 0
    # A later, smaller load does not lower the recorded peak.
    send(fake_llm)
    assert fake_llm.max_in_flight == 4


def test_sequential_requests_never_overlap(fake_llm):
    fake_llm.first_delay_s = 0
    fake_llm.token_delay_s = 0
    fake_llm.failures = ["http-500", "stream-error", "truncated"]

    async def go():
        async with httpx.AsyncClient() as client:
            for _ in range(20):
                try:
                    await stream_chat(client, fake_llm.url, "fake", "hi")
                except (httpx.HTTPError, StreamError):
                    pass  # injected above

    asyncio.run(go())
    assert fake_llm.max_in_flight == 1
