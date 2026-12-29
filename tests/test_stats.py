import pytest

from llm_serve_bench.cli import main
from llm_serve_bench.client import RequestResult
from llm_serve_bench.runner import LoadResult, RequestError
from llm_serve_bench.stats import Percentiles, percentile, summarize


def result(ttft_s=0.1, total_s=1.0, output_tokens=5, inter_chunk_s=(0.1, 0.1, 0.1, 0.1)):
    return RequestResult(ttft_s, total_s, output_tokens, list(inter_chunk_s))


def test_percentile_matches_hand_computed_values():
    # Four values span positions 0 to 3, so p50 is at 1.5, p95 at 2.85 and p99 at 2.97.
    values = [40.0, 10.0, 30.0, 20.0]
    assert percentile(values, 0) == 10
    assert percentile(values, 50) == 25
    assert percentile(values, 95) == pytest.approx(38.5)
    assert percentile(values, 99) == pytest.approx(39.7)
    assert percentile(values, 100) == 40
    # With 101 values each percentile falls exactly on one of them.
    assert percentile([float(i) for i in range(101)], 95) == 95


def test_inter_token_latency_ignores_chunking():
    # Nine tokens over 0.8 s after the first, sent one by one or packed into two chunks.
    single = result(output_tokens=9, inter_chunk_s=[0.1] * 8)
    packed = result(output_tokens=9, inter_chunk_s=[0.8])
    assert single.inter_token_s == pytest.approx(0.1)
    assert packed.inter_token_s == pytest.approx(0.1)


def test_summary():
    outcomes = [
        result(ttft_s=0.1, total_s=1.0, output_tokens=10),
        RequestError("HTTP 429", "Too Many Requests"),
        result(ttft_s=0.3, total_s=3.0, output_tokens=30),
        RequestError("HTTP 429", "Too Many Requests"),
        RequestError("ReadTimeout", "timed out"),
    ]
    summary = summarize(LoadResult(outcomes, duration_s=4.0))
    assert (summary.requests, summary.succeeded) == (5, 2)
    assert summary.error_rate == pytest.approx(0.6)
    assert summary.errors == {"HTTP 429": 2, "ReadTimeout": 1}
    # Rates use the wall clock of the run, not the sum of request times.
    assert summary.output_tokens_per_s == pytest.approx(10)
    assert summary.requests_per_s == pytest.approx(0.5)
    assert summary.ttft_s.p50 == pytest.approx(0.2)
    assert summary.total_s.p50 == pytest.approx(2.0)


def test_no_successful_requests():
    summary = summarize(LoadResult([RequestError("HTTP 500", "")] * 2, duration_s=1.0))
    assert summary.error_rate == 1
    assert summary.output_tokens_per_s == 0
    assert summary.ttft_s is summary.inter_token_s is summary.total_s is None


def test_single_request_with_one_token():
    outcome = result(ttft_s=0.2, output_tokens=1, inter_chunk_s=[])
    summary = summarize(LoadResult([outcome], duration_s=1.0))
    assert summary.ttft_s == Percentiles(0.2, 0.2, 0.2)
    # One token has no gap to measure.
    assert summary.inter_token_s is None


def test_cli_prints_summary(fake_llm, capsys):
    fake_llm.failures = ["http-500"]
    args = ["run", "--base-url", fake_llm.url, "--model", "fake", "--requests", "4"]
    assert main(args) == 0
    out = capsys.readouterr().out
    assert "Failed         1 (25.0%)" in out
    rows = {line[:15].strip(): line[15:].split() for line in out.splitlines()}
    assert float(rows["TTFT"][0]) >= fake_llm.first_delay_s * 1000
    assert float(rows["Inter-token"][0]) > 0
    assert float(rows["Output speed"][0]) > 0


def test_cli_prints_na_without_successes(fake_llm, capsys):
    fake_llm.failures = ["http-500"]
    args = ["run", "--base-url", fake_llm.url, "--model", "fake", "--requests", "1"]
    assert main(args) == 1
    assert "n/a" in capsys.readouterr().out
