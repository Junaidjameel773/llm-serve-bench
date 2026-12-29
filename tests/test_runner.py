import asyncio
from collections import Counter

import pytest

from llm_serve_bench.cli import main
from llm_serve_bench.runner import run_load


def load(server, concurrency, requests, **kwargs):
    prompts = ["hi"] * requests
    return asyncio.run(run_load(server.url, "fake", prompts, concurrency=concurrency, **kwargs))


def test_concurrency_is_reached_and_never_exceeded(fake_llm):
    result = load(fake_llm, concurrency=4, requests=20)
    assert len(result.successes) == 20
    assert fake_llm.max_in_flight == 4
    # Five rounds of requests, each at least as long as the first-token delay.
    assert result.duration_s >= 5 * fake_llm.first_delay_s


def test_connection_pool_does_not_cap_concurrency(fake_llm):
    # httpx allows 100 connections by default. The delay lets all requests arrive.
    fake_llm.first_delay_s = 2
    result = load(fake_llm, concurrency=110, requests=110)
    assert len(result.successes) == 110
    assert fake_llm.max_in_flight == 110


def test_fewer_requests_than_concurrency(fake_llm):
    result = load(fake_llm, concurrency=8, requests=3)
    assert len(result.outcomes) == 3
    assert fake_llm.max_in_flight <= 3


def test_run_finishes_when_some_requests_fail(fake_llm):
    fake_llm.failures = ["http-500", "http-429", "stream-error", "truncated", "stall"]
    result = load(fake_llm, concurrency=2, requests=12, timeout_s=0.5)
    assert len(result.outcomes) == 12
    assert len(result.successes) == 7
    assert Counter(e.type for e in result.errors) == {
        "HTTP 500": 1,
        "HTTP 429": 1,
        "StreamError": 2,
        "ReadTimeout": 1,
    }
    assert all(e.message for e in result.errors)


def test_cli_run(fake_llm, capsys):
    fake_llm.failures = ["http-429"]
    args = ["run", "--base-url", fake_llm.url, "--model", "fake"]
    assert main([*args, "--concurrency", "2", "--requests", "6"]) == 0
    captured = capsys.readouterr()
    assert "Succeeded      5" in captured.out
    assert "1 x HTTP 429: Too Many Requests" in captured.err


def test_cli_run_fails_when_no_request_succeeds(fake_llm):
    fake_llm.failures = ["http-500"] * 3
    args = ["run", "--base-url", fake_llm.url, "--model", "fake", "--requests", "3"]
    assert main(args) == 1


@pytest.mark.parametrize("flag", ["--concurrency", "--requests"])
def test_cli_run_rejects_zero(flag, capsys):
    with pytest.raises(SystemExit):
        main(["run", "--model", "fake", flag, "0"])
    assert "must be at least 1" in capsys.readouterr().err
