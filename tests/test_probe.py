import asyncio

import httpx
import pytest

from llm_serve_bench.cli import main
from llm_serve_bench.client import StreamError, stream_chat


def run(base_url, max_tokens=64, timeout=5.0):
    async def go():
        async with httpx.AsyncClient(timeout=timeout) as client:
            return await stream_chat(client, base_url, "fake", "hi", max_tokens)

    return asyncio.run(go())


def test_measures_stream(fake_llm):
    result = run(fake_llm.url)
    # The empty role chunk arrives first and must not count as the first token.
    assert result.ttft_s >= fake_llm.first_delay_s
    assert result.total_s > result.ttft_s
    assert result.output_tokens == fake_llm.tokens
    assert len(result.inter_chunk_s) == fake_llm.tokens - 1
    assert result.decode_tokens_per_s > 0


@pytest.mark.parametrize(
    ("failure", "error"),
    [
        ("http-500", httpx.HTTPStatusError),
        ("http-429", httpx.HTTPStatusError),
        ("stream-error", StreamError),
        ("truncated", StreamError),
        ("stall", httpx.ReadTimeout),
    ],
)
def test_failures_raise(fake_llm, failure, error):
    fake_llm.failures = [failure]
    with pytest.raises(error):
        run(fake_llm.url, timeout=0.5)


def replay(*events):
    """Run stream_chat against fixed events, for payloads the fake server never sends."""
    text = "".join(f"data: {event}\n\n" for event in events)

    async def go():
        transport = httpx.MockTransport(lambda request: httpx.Response(200, text=text))
        async with httpx.AsyncClient(transport=transport) as client:
            return await stream_chat(client, "http://test/v1", "fake", "hi")

    return asyncio.run(go())


def test_null_delta_is_ignored():
    content = '{"choices": [{"delta": {"content": "a"}}]}'
    assert replay(content, '{"choices": [{"delta": null}]}', "[DONE]").output_tokens == 1


@pytest.mark.parametrize("event", ["[]", "null", "{"])
def test_malformed_event_is_a_stream_error(event):
    with pytest.raises(StreamError):
        replay(event)


def test_cli_probe(fake_llm, capsys):
    fake_llm.failures = [None, "http-500"]
    assert main(["probe", "--base-url", fake_llm.url, "--model", "fake"]) == 0
    assert "TTFT" in capsys.readouterr().out
    assert main(["probe", "--base-url", fake_llm.url, "--model", "fake"]) == 1
