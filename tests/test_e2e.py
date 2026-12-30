"""The whole workflow through the installed command: sweep, save, compare, charts."""

import os
import subprocess
import sysconfig
import tomllib
from pathlib import Path

import pytest

from llm_serve_bench.results import load_results

COMMAND = Path(sysconfig.get_path("scripts")) / "llm-serve-bench"

SWEEP = """
prompt_tokens = [16]
output_tokens = [4]
concurrency = [1, 2]
requests = 10
"""


def run_command(*args, status=0):
    # Settings of the developer's shell must not change the result.
    env = {name: value for name, value in os.environ.items() if not name.startswith("LSB_")}
    result = subprocess.run(
        [COMMAND, *args], env=env, capture_output=True, text=True, encoding="utf-8", timeout=30
    )
    assert result.returncode == status, result.stderr
    return result.stdout


def test_version_matches_the_project_file_and_changelog():
    root = Path(__file__).parent.parent
    project = tomllib.loads((root / "pyproject.toml").read_text(encoding="utf-8"))["project"]
    assert run_command("--version") == f"llm-serve-bench {project['version']}\n"
    changelog = (root / "CHANGELOG.md").read_text(encoding="utf-8")
    assert f"\n## {project['version']} - " in changelog


def test_exit_status_reaches_the_shell(fake_llm, tmp_path):
    # Scripts and CI jobs rely on the status, and unit tests only see what main() returns.
    fake_llm.failures = ["http-500"] * 2
    server = ["--base-url", fake_llm.url, "--model", "fake"]
    output = run_command("run", *server, "--requests", "2", status=1)
    assert "Failed         2 (100.0%)" in output
    run_command("compare", tmp_path / "missing.json", tmp_path / "missing.json", status=2)


def test_sweep_compare_and_charts(fake_llm, tmp_path):
    pytest.importorskip("matplotlib")
    (tmp_path / "sweep.toml").write_text(SWEEP)

    def sweep(label):
        path = tmp_path / "results" / f"{label}.json"
        server = ["--base-url", fake_llm.url, "--model", "fake"]
        files = ["--sweep", tmp_path / "sweep.toml", "--output", path]
        return path, run_command("run", *server, *files, "--label", label)

    good, _ = sweep("good")
    # Two failures among the 10 requests at concurrency 1, then one among the 10 at concurrency 2.
    fake_llm.failures = ["http-500", None, "truncated", *[None] * 7, "stream-error"]
    flaky, output = sweep("flaky")
    assert "Failed         2 (20.0%)" in output
    assert "Failed         1 (10.0%)" in output

    charts = tmp_path / "charts"
    header, _, *rows = [
        [cell.strip() for cell in line.strip("|").split("|")]
        for line in run_command("compare", good, flaky, "--charts", charts).splitlines()
    ]
    table = [dict(zip(header, row, strict=True)) for row in rows]
    assert [(row["Concurrency"], row["Run"], row["Error rate"]) for row in table] == [
        ("1", "good", "0.0%"),
        ("1", "flaky", "20.0%"),
        ("2", "good", "0.0%"),
        ("2", "flaky", "10.0%"),
    ]
    assert sorted(path.name for path in charts.iterdir()) == ["throughput.png", "ttft-p95.png"]

    # Every request waits for the server's delay, so a lower TTFT would be a measuring error.
    ttfts = [
        r.ttft_s
        for path in (good, flaky)
        for run in load_results(path).runs
        for r in run.result.successes
    ]
    assert len(ttfts) == 40 - 3
    assert min(ttfts) >= fake_llm.first_delay_s
    assert all(
        float(row["TTFT p50 (ms)"].split()[0]) >= fake_llm.first_delay_s * 1000 for row in table
    )
