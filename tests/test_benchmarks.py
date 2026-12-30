"""Checks on the published results in docs/benchmarks. No GPU needed."""

from pathlib import Path

import pytest

from llm_serve_bench.compare import load_runs, markdown_table
from llm_serve_bench.results import load_results
from llm_serve_bench.sweep import Sweep, load_sweep

BENCHMARKS = Path(__file__).parent.parent / "docs" / "benchmarks"
DIRECTORIES = sorted(path.parent for path in BENCHMARKS.glob("*/README.md"))


@pytest.mark.parametrize("directory", DIRECTORIES, ids=lambda path: path.name)
def test_table_matches_the_raw_results(directory):
    table = (directory / "table.md").read_text(encoding="utf-8")
    # The runs in the order of the table, which decides what the changes are relative to.
    names = list(dict.fromkeys(line.split(" | ")[3] for line in table.splitlines()[2:]))
    paths = [directory / f"{name}.json" for name in names]
    assert sorted(paths) == sorted(directory.glob("*.json"))

    names, runs = load_runs(paths)
    assert markdown_table(names, runs) == table.rstrip("\n")
    assert all(run.keys() == runs[0].keys() for run in runs)


def test_readme_results_match_the_raw_results():
    readme = (BENCHMARKS.parent.parent / "README.md").read_text(encoding="utf-8")
    section = readme.partition("\n## Results\n")[2].partition("\n## ")[0]
    published = [line for line in section.splitlines() if line.startswith("|")][2:]

    expected = []
    for server in ("vLLM", "llama.cpp", "Ollama"):
        paths = [BENCHMARKS / "servers" / f"{server.lower()}-run{i}.json" for i in (1, 2)]
        _, rounds = load_runs(paths)
        for concurrency in (1, 4, 8):
            summaries = [runs[128, 128, concurrency] for runs in rounds]
            speed = " / ".join(f"{s.output_tokens_per_s:.1f}" for s in summaries)
            ttft = " / ".join(f"{s.ttft_s.p95 * 1000:.1f}" for s in summaries)
            expected.append(f"| {server} | {concurrency} | {speed} | {ttft} |")
    assert published == expected


@pytest.mark.parametrize("directory", DIRECTORIES, ids=lambda path: path.name)
def test_runs_followed_the_published_sweep(directory):
    sweep = load_sweep(directory / "sweep.toml", defaults=Sweep([], [], [], requests=0))
    seeds = {}
    for path in directory.glob("*.json"):
        results = load_results(path)
        settings = [run.settings for run in results.runs]
        assert [
            (s["prompt_tokens"], s["output_tokens"], s["concurrency"]) for s in settings
        ] == sweep.combinations()
        assert {(s["requests"], s["warmup_requests"]) for s in settings} == {
            (sweep.requests, sweep.warmup_requests)
        }
        assert all(len(run.result.outcomes) == sweep.requests for run in results.runs)
        # Within a round, everything that is compared must have received the same prompts.
        round_name = path.stem.rpartition("-")[2]
        assert seeds.setdefault(round_name, settings[0]["seed"]) == settings[0]["seed"]
    assert len(set(seeds.values())) == len(seeds) >= 2
