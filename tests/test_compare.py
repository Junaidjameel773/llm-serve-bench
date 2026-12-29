import pytest

from llm_serve_bench.cli import main
from llm_serve_bench.client import RequestResult
from llm_serve_bench.results import Results, Run, save_results
from llm_serve_bench.runner import LoadResult, RequestError


def make_run(concurrency, ttft_s=0.1, gap_s=0.01, errors=0, price=0.36, prompt_tokens=128):
    """One second with one request of 101 output tokens, plus failed requests."""
    outcomes = [RequestResult(ttft_s, 1.0, 101, [gap_s] * 100)]
    outcomes += [RequestError("HTTP 500", "")] * errors
    settings = {
        "prompt_tokens": prompt_tokens,
        "output_tokens": 101,
        "concurrency": concurrency,
        "gpu_hourly_price": price,
    }
    return Run(settings, LoadResult(outcomes, 1.0))


@pytest.fixture
def save(tmp_path):
    def go(name, label, *runs):
        path = tmp_path / name
        save_results(
            path,
            Results("2026-01-02T03:04:05+00:00", "0.1.0", "http://x/v1", "m", label, None, [*runs]),
        )
        return str(path)

    return go


@pytest.fixture
def table(capsys):
    """Run compare and return the rows as lists of cells, without the two header lines."""

    def go(*paths):
        assert main(["compare", *paths]) == 0
        lines = capsys.readouterr().out.splitlines()
        assert {line.count("|") - line.count("\\|") for line in lines} == {12}
        return [[c.strip() for c in line[1:-1].split(" | ")] for line in lines[2:]]

    return go


def test_values_and_changes(save, table):
    a = save("a.json", "fp16", make_run(4))
    b = save("b.json", "4-bit", make_run(4, ttft_s=0.05, gap_s=0.012, errors=1, price=0.72))
    # 101 tokens/s is 363,600 tokens per hour, so 0.36 per hour is 0.9901 per million.
    assert table(a, b) == [
        ["128", "101", "4", "fp16"] + ["100.0", "100.0", "10.0", "10.0", "101.0", "0.0%", "0.9901"],
        ["128", "101", "4", "4-bit"]
        + ["50.0 (-50.0%)", "50.0 (-50.0%)", "12.0 (+20.0%)", "12.0 (+20.0%)"]
        + ["101.0 (+0.0%)", "50.0%", "1.9802 (+100.0%)"],
    ]


def test_rows_are_matched_and_missing_ones_shown(save, table):
    # The files list their runs in different orders.
    a = save("a.json", "a", make_run(8), make_run(1))
    b = save("b.json", "b", make_run(1), make_run(2), make_run(1, prompt_tokens=64))
    rows = table(a, b)
    assert [(r[0], r[2], r[3], r[4]) for r in rows] == [
        ("64", "1", "a", "missing"),
        # Nothing to compare with, so no change is shown.
        ("64", "1", "b", "100.0"),
        ("128", "1", "a", "100.0"),
        ("128", "1", "b", "100.0 (+0.0%)"),
        ("128", "2", "a", "missing"),
        ("128", "2", "b", "100.0"),
        ("128", "8", "a", "100.0"),
        ("128", "8", "b", "missing"),
    ]


def test_values_that_were_not_measured(save, table):
    failed = Run(make_run(1).settings, LoadResult([RequestError("HTTP 500", "")], 1.0))
    a = save("a.json", "a", failed)
    b = save("b.json", "b", make_run(1, price=None))
    first, second = table(a, b)
    assert first[4:] == ["n/a"] * 4 + ["0.0", "100.0%", "n/a"]
    assert second[4:] == ["100.0", "100.0", "10.0", "10.0", "101.0", "0.0%", "n/a"]


def test_run_names(save, table):
    paths = [
        save("no-label.json", None, make_run(1)),
        save("b.json", "same", make_run(1)),
        save("c.json", "same", make_run(1)),
        save("d.json", "a|b\nc", make_run(1)),
    ]
    names = [row[3] for row in table(*paths)]
    assert names == ["no-label", f"same ({paths[1]})", f"same ({paths[2]})", "a\\|b c"]


def test_unusable_files(save, tmp_path, capsys):
    good = save("a.json", "a", make_run(1))
    bad = tmp_path / "bad.json"
    bad.write_text('{"schema_version": 99}')
    no_settings = save("b.json", "b", Run({}, LoadResult([], 1.0)))
    for path, message in [
        (str(bad), "unknown schema version"),
        (str(tmp_path / "missing.json"), "missing.json"),
        (no_settings, "'prompt_tokens' is missing"),
    ]:
        assert main(["compare", good, path]) == 2
        captured = capsys.readouterr()
        assert message in captured.err
        assert captured.out == ""


def test_needs_two_files(save, capsys):
    with pytest.raises(SystemExit):
        main(["compare", save("a.json", "a", make_run(1))])
    assert "required: FILE" in capsys.readouterr().err


def test_compares_files_written_by_run(fake_llm, tmp_path, table, capsys):
    paths = [str(tmp_path / name) for name in ("a.json", "b.json")]
    for path in paths:
        args = ["run", "--base-url", fake_llm.url, "--model", "fake", "--requests", "2"]
        assert main([*args, "--output", path]) == 0
    capsys.readouterr()  # Skip what run printed.
    assert len(table(*paths)) == 2
