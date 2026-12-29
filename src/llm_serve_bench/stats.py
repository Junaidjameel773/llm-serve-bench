"""Summarize the per-request results of a load run. No network access."""

from collections import Counter
from collections.abc import Iterable
from dataclasses import dataclass

from llm_serve_bench.runner import LoadResult


@dataclass(frozen=True)
class Percentiles:
    p50: float
    p95: float
    p99: float


@dataclass(frozen=True)
class Summary:
    requests: int
    succeeded: int
    duration_s: float
    error_rate: float
    errors: dict[str, int]
    # Throughput and latency cover successful requests only.
    requests_per_s: float
    output_tokens_per_s: float
    # None when no request gave a value.
    ttft_s: Percentiles | None
    inter_token_s: Percentiles | None
    total_s: Percentiles | None
    # In the currency of the price. None without a price or without any output.
    cost_per_1m_output_tokens: float | None = None


def cost_per_1m_tokens(gpu_hourly_price: float | None, tokens_per_s: float) -> float | None:
    if gpu_hourly_price is None or tokens_per_s <= 0:
        return None
    return gpu_hourly_price / (tokens_per_s * 3600) * 1_000_000


def percentile(values: list[float], q: float) -> float:
    """Percentile q (0 to 100) of a non-empty list, interpolating between the closest values."""
    ordered = sorted(values)
    position = (len(ordered) - 1) * q / 100
    low = int(position)
    high = min(low + 1, len(ordered) - 1)
    return ordered[low] + (ordered[high] - ordered[low]) * (position - low)


def percentiles(values: Iterable[float | None]) -> Percentiles | None:
    known = [v for v in values if v is not None]
    if not known:
        return None
    return Percentiles(*(percentile(known, q) for q in (50, 95, 99)))


def summarize(load: LoadResult, gpu_hourly_price: float | None = None) -> Summary:
    ok = load.successes
    requests = len(load.outcomes)

    def per_second(count: int) -> float:
        return count / load.duration_s if load.duration_s > 0 else 0.0

    output_tokens_per_s = per_second(sum(r.output_tokens for r in ok))

    return Summary(
        requests=requests,
        succeeded=len(ok),
        duration_s=load.duration_s,
        error_rate=len(load.errors) / requests if requests else 0.0,
        errors=dict(Counter(e.type for e in load.errors)),
        requests_per_s=per_second(len(ok)),
        output_tokens_per_s=output_tokens_per_s,
        ttft_s=percentiles(r.ttft_s for r in ok),
        inter_token_s=percentiles(r.inter_token_s for r in ok),
        total_s=percentiles(r.total_s for r in ok),
        cost_per_1m_output_tokens=cost_per_1m_tokens(gpu_hourly_price, output_tokens_per_s),
    )
