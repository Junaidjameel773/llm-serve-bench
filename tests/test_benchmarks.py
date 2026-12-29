"""Checks on the published results in docs/benchmarks. No GPU needed."""

from pathlib import Path

import pytest

from llm_serve_bench.compare import load_runs, markdown_table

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
