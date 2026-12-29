"""Compare saved runs in a Markdown table."""

from collections import Counter
from pathlib import Path

from llm_serve_bench.results import Results, ResultsError, load_results
from llm_serve_bench.stats import Summary, summarize

HEADERS = [
    "Prompt tokens",
    "Output tokens",
    "Concurrency",
    "Run",
    "TTFT p50 (ms)",
    "TTFT p95 (ms)",
    "Inter-token p50 (ms)",
    "Inter-token p95 (ms)",
    "Output tokens/s",
    "Error rate",
    "Cost per 1M",
]

# Prompt tokens, output tokens and concurrency, as requested rather than as measured.
Combination = tuple[int, int, int]


def summaries(path: Path, results: Results) -> dict[Combination, Summary]:
    try:
        return {
            (s["prompt_tokens"], s["output_tokens"], s["concurrency"]): summarize(
                run.result, s.get("gpu_hourly_price")
            )
            for run in results.runs
            for s in [run.settings]
        }
    except KeyError as exc:
        raise ResultsError(f"{path}: damaged results file: setting {exc} is missing") from exc


def run_names(paths: list[Path], files: list[Results]) -> list[str]:
    """The labels, or file names for runs without one. Repeated names get the path added."""
    names = [results.label or path.stem for path, results in zip(paths, files, strict=True)]
    counts = Counter(names)
    names = [
        f"{name} ({path})" if counts[name] > 1 else name
        for name, path in zip(names, paths, strict=True)
    ]
    # Line breaks would break the table and the chart legend.
    return [" ".join(name.split()) for name in names]


def cells(summary: Summary | None, base: Summary | None) -> list[str]:
    """The measured columns of one row, with changes against `base` if it is given."""
    if summary is None:
        return ["missing"] * 7

    def values(s: Summary) -> list[float | None]:
        ttft, inter_token = s.ttft_s, s.inter_token_s
        return [
            ttft and ttft.p50 * 1000,
            ttft and ttft.p95 * 1000,
            inter_token and inter_token.p50 * 1000,
            inter_token and inter_token.p95 * 1000,
            s.output_tokens_per_s,
            s.cost_per_1m_output_tokens,
        ]

    def cell(value: float | None, base_value: float | None, digits: int) -> str:
        if value is None:
            return "n/a"
        change = f" ({value / base_value - 1:+.1%})" if base_value else ""
        return f"{value:.{digits}f}{change}"

    base_values = values(base) if base else [None] * 6
    row = [
        cell(value, base_value, digits)
        for value, base_value, digits in zip(
            values(summary), base_values, (1, 1, 1, 1, 1, 4), strict=True
        )
    ]
    # No change for the error rate, as a percentage of a percentage is easy to misread.
    row.insert(5, f"{summary.error_rate:.1%}")
    return row


def load_runs(paths: list[Path]) -> tuple[list[str], list[dict[Combination, Summary]]]:
    """The name and the summaries of each file.

    Raises OSError or ResultsError if a file cannot be used.
    """
    files = [load_results(path) for path in paths]
    runs = [summaries(path, results) for path, results in zip(paths, files, strict=True)]
    return run_names(paths, files), runs


def markdown_table(names: list[str], runs: list[dict[Combination, Summary]]) -> str:
    # A pipe in a name would start a new cell.
    names = [name.replace("|", "\\|") for name in names]
    rows = [HEADERS, ["---:"] * 3 + ["---"] + ["---:"] * 7]
    for combination in sorted(set().union(*runs)):
        base = runs[0].get(combination)
        for i, (name, run) in enumerate(zip(names, runs, strict=True)):
            measured = cells(run.get(combination), base if i else None)
            rows.append([*map(str, combination), name, *measured])
    return "\n".join(f"| {' | '.join(row)} |" for row in rows)
