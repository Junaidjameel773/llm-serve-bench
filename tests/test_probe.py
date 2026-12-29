import asyncio

import httpx
import pytest
from conftest import FIRST_DELAY_S, TOKENS

from llm_serve_bench.cli import main
from llm_serve_bench.client import StreamError, stream_chat


def run(base_url, model="ok"):
    async def go():
        async with httpx.AsyncClient() as client:
            return await stream_chat(client, base_url, model, "hi")

    return asyncio.run(go())


def test_measures_stream(fake_llm):
    result = run(fake_llm)
    # The empty role chunk arrives first and must not count as the first token.
    assert result.ttft_s >= FIRST_DELAY_S
    assert result.total_s > result.ttft_s
    assert result.output_tokens == TOKENS
    assert len(result.inter_chunk_s) == TOKENS - 1
    assert result.decode_tokens_per_s > 0


@pytest.mark.parametrize(
    ("model", "error"),
    [
        ("http-error", httpx.HTTPStatusError),
        ("stream-error", StreamError),
        ("truncated", StreamError),
    ],
)
def test_failures_raise(fake_llm, model, error):
    with pytest.raises(error):
        run(fake_llm, model)


def test_cli_probe(fake_llm, capsys):
    assert main(["probe", "--base-url", fake_llm, "--model", "ok"]) == 0
    assert "TTFT" in capsys.readouterr().out
    assert main(["probe", "--base-url", fake_llm, "--model", "http-error"]) == 1
