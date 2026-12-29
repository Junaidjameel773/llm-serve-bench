import json

import pytest

from llm_serve_bench.cli import main
from llm_serve_bench.client import RequestResult
from llm_serve_bench.results import (
    Results,
    ResultsError,
    Run,
    load_results,
    save_results,
    strip_credentials,
)
from llm_serve_bench.runner import LoadResult, RequestError
from llm_serve_bench.stats import summarize


def make_results(**changes):
    outcomes = [
        RequestResult(0.1, 0.4, 3, [0.1, 0.2]),
        RequestError("HTTP 429", "Too Many Requests"),
        RequestResult(0.2, 0.2, 1, []),
    ]
    fields = {
        "created_at": "2026-01-02T03:04:05+00:00",
        "tool_version": "0.1.0",
        "base_url": "http://localhost:8000/v1",
        "model": "fake",
        "label": "fp16",
        "note": "RTX 3060 Ti",
        "runs": [Run({"concurrency": 2}, LoadResult(outcomes, 0.5))],
    }
    return Results(**(fields | changes))


def test_round_trip(tmp_path):
    path = tmp_path / "run.json"
    results = make_results()
    save_results(path, results)
    loaded = load_results(path)
    assert loaded == results
    saved = json.loads(path.read_text())["runs"][0]["summary"]
    assert saved["ttft_s"]["p50"] == summarize(loaded.runs[0].result).ttft_s.p50


@pytest.mark.parametrize(
    ("text", "message"),
    [
        ("{", "not a JSON file"),
        ("[]", "schema_version is missing"),
        ('{"schema_version": 99}', "unknown schema version 99"),
        ('{"schema_version": 1}', "damaged results file"),
        ('{"schema_version": 1, "runs": [{"requests": [{}]}]}', "damaged results file"),
    ],
)
def test_unusable_file(tmp_path, text, message):
    path = tmp_path / "run.json"
    path.write_text(text)
    with pytest.raises(ResultsError, match=message):
        load_results(path)


@pytest.mark.parametrize(
    ("url", "expected"),
    [
        ("http://localhost:8000/v1", "http://localhost:8000/v1"),
        ("https://user:pass@host:8000/v1", "https://host:8000/v1"),
        ("https://user:p@ss?word@host/v1", "https://host/v1"),
        ("user:pass@host/v1", "host/v1"),
        ("https://host/v1?key=secret#secret", "https://host/v1"),
    ],
)
def test_strip_credentials(url, expected):
    assert strip_credentials(url) == expected


@pytest.fixture
def cli_run(fake_llm):
    def go(*flags, url=fake_llm.url):
        return main(["run", "--base-url", url, "--model", "fake", "--requests", "3", *flags])

    return go


def test_cli_saves_run(cli_run, tmp_path, fake_llm):
    fake_llm.failures = ["http-500"]
    path = tmp_path / "new" / "run.json"
    assert cli_run("--output", str(path), "--label", "fp16", "--note", "RTX 3060 Ti") == 0
    results = load_results(path)
    assert (results.model, results.label, results.note) == ("fake", "fp16", "RTX 3060 Ti")
    assert results.base_url == fake_llm.url
    [run] = results.runs
    assert run.settings["requests"] == 3
    # The seed is saved even when it was chosen at random, so the prompts can be sent again.
    assert isinstance(run.settings["seed"], int)
    assert (run.settings["prompt_tokens"], run.settings["output_tokens"]) == (128, 64)
    assert run.result.successes[0].prompt_tokens == 128
    assert len(run.result.successes) == 2
    assert [e.type for e in run.result.errors] == ["HTTP 500"]


def test_secrets_are_not_written(cli_run, tmp_path, fake_llm, monkeypatch):
    monkeypatch.setenv("LSB_API_KEY", "sk-secret")
    path = tmp_path / "run.json"
    url = fake_llm.url.replace("http://", "http://someone:hunter2@")
    assert cli_run("--output", str(path), url=url) == 0
    # A server may repeat the rejected key in its error.
    echoed = LoadResult([RequestError("StreamError", "bad key sk-secret")], 1.0)
    echo_path = tmp_path / "echo.json"
    save_results(echo_path, make_results(runs=[Run({}, echoed)]), api_key="sk-secret")
    for text in (path.read_text(), echo_path.read_text()):
        assert not any(secret in text for secret in ("sk-secret", "someone", "hunter2"))


def test_existing_file_needs_force(cli_run, tmp_path, fake_llm, capsys):
    path = tmp_path / "run.json"
    path.write_text("keep me")
    assert cli_run("--output", str(path)) == 2
    assert "--force" in capsys.readouterr().err
    assert path.read_text() == "keep me"
    # It must fail before the load starts.
    assert fake_llm.max_in_flight == 0
    assert cli_run("--output", str(path), "--force") == 0
    assert len(load_results(path).runs) == 1


def test_label_without_output_is_rejected(cli_run, capsys):
    assert cli_run("--label", "fp16") == 2
    assert "need --output" in capsys.readouterr().err
