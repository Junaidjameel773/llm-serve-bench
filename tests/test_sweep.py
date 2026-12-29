from pathlib import Path

import pytest

from llm_serve_bench import cli
from llm_serve_bench.results import load_results
from llm_serve_bench.sweep import Sweep, SweepError, load_sweep

DEFAULTS = Sweep(prompt_tokens=[10], output_tokens=[3], concurrency=[2], requests=4)


@pytest.fixture
def sweep_file(tmp_path):
    def write(text):
        path = tmp_path / "sweep.toml"
        path.write_text(text)
        return path

    return write


def test_combinations_are_in_a_fixed_order(sweep_file):
    path = sweep_file("concurrency = [4, 1]\nprompt_tokens = [20, 10]\nwarmup_requests = 1")
    sweep = load_sweep(path, DEFAULTS)
    assert sweep.combinations() == [(20, 3, 4), (20, 3, 1), (10, 3, 4), (10, 3, 1)]
    assert (sweep.requests, sweep.warmup_requests) == (4, 1)


@pytest.mark.parametrize(
    ("text", "message"),
    [
        ("concurrency = [", "not a TOML file"),
        ("concurency = [1]", "unknown field 'concurency'"),
        ("concurrency = 4", "concurrency must be a list"),
        ("concurrency = []", "concurrency must be a list"),
        ("prompt_tokens = [0]", "prompt_tokens must be a list"),
        ("output_tokens = [1.5]", "output_tokens must be a list"),
        ("output_tokens = [true]", "output_tokens must be a list"),
        ("concurrency = [1, 1]", "concurrency contains a value twice"),
        ("requests = 0", "requests must be"),
        ('requests = "5"', "requests must be"),
        ("warmup_requests = -1", "warmup_requests must be"),
        ("concurrency = [1, 8]", "requests is 4"),
    ],
)
def test_invalid_file_names_the_field(sweep_file, text, message):
    with pytest.raises(SweepError, match=message):
        load_sweep(sweep_file(text), DEFAULTS)


def test_example_file_is_valid():
    example = Path(__file__).parent.parent / "examples" / "sweep.toml"
    assert len(load_sweep(example, DEFAULTS).combinations()) == 6


@pytest.fixture
def cli_sweep(fake_llm, tmp_path):
    def go(sweep_path, *flags):
        args = ["run", "--base-url", fake_llm.url, "--model", "fake", "--sweep", str(sweep_path)]
        return cli.main([*args, "--output", str(tmp_path / "out.json"), *flags])

    return go


GRID = """
prompt_tokens = [10, 20]
output_tokens = [3]
concurrency = [1, 2]
requests = 4
warmup_requests = 2
"""


def test_cli_sweep(cli_sweep, sweep_file, tmp_path, fake_llm):
    # The failure hits a warm-up request, so it must not show up in the results.
    fake_llm.failures = ["http-500"]
    assert cli_sweep(sweep_file(GRID), "--seed", "5") == 0
    runs = load_results(tmp_path / "out.json").runs
    grid = [(r.settings["prompt_tokens"], r.settings["concurrency"]) for r in runs]
    assert grid == [(10, 1), (10, 2), (20, 1), (20, 2)]
    assert [len(r.result.successes) for r in runs] == [4] * 4
    assert not any(r.result.errors for r in runs)
    assert [r.result.successes[0].prompt_tokens for r in runs] == [10, 10, 20, 20]
    assert len(fake_llm.bodies) == 4 * (2 + 4)
    # A prompt that starts like an earlier one could be answered from the prefix cache.
    prompts = [b["messages"][0]["content"].split() for b in fake_llm.bodies]
    assert len({tuple(p[:6]) for p in prompts}) == len(prompts)


def test_interrupted_sweep_keeps_finished_runs(cli_sweep, sweep_file, tmp_path, monkeypatch):
    real, calls = cli.run_load, []

    def interrupted(*args, **kwargs):
        calls.append(1)
        if len(calls) == 3:
            raise KeyboardInterrupt
        return real(*args, **kwargs)

    monkeypatch.setattr(cli, "run_load", interrupted)
    with pytest.raises(KeyboardInterrupt):
        cli_sweep(sweep_file(GRID.replace("warmup_requests = 2", "")))
    assert len(load_results(tmp_path / "out.json").runs) == 2
    assert [p.name for p in tmp_path.glob("out*")] == ["out.json"]


def test_cli_sweep_fails_if_a_combination_has_no_success(cli_sweep, sweep_file, tmp_path, fake_llm):
    fake_llm.failures = ["http-500"] * 2
    assert cli_sweep(sweep_file("concurrency = [1, 2]\nrequests = 2")) == 1
    assert len(load_results(tmp_path / "out.json").runs) == 2


def test_cli_rejects_bad_sweep_before_sending(cli_sweep, sweep_file, tmp_path, fake_llm, capsys):
    assert cli_sweep(sweep_file("concurrency = [0]")) == 2
    assert "concurrency must be" in capsys.readouterr().err
    assert cli_sweep(tmp_path / "missing.toml") == 2
    assert fake_llm.bodies == []
    assert not (tmp_path / "out.json").exists()


def test_cli_sweep_needs_output(sweep_file, capsys):
    assert cli.main(["run", "--model", "fake", "--sweep", str(sweep_file(GRID))]) == 2
    assert "--output" in capsys.readouterr().err
