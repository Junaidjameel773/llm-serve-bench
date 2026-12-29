import json

import pytest

from llm_serve_bench.cli import main
from llm_serve_bench.stats import cost_per_1m_tokens


def test_cost_matches_hand_computed_value():
    # 100 tokens/s is 360,000 tokens per hour, so 0.72 per hour is 2 per million tokens.
    assert cost_per_1m_tokens(0.72, 100) == pytest.approx(2)
    assert cost_per_1m_tokens(0, 100) == 0


@pytest.mark.parametrize(("hourly_price", "speed"), [(None, 100), (0.72, 0)])
def test_cost_is_omitted(hourly_price, speed):
    assert cost_per_1m_tokens(hourly_price, speed) is None


@pytest.fixture
def saved_run(fake_llm, tmp_path, monkeypatch):
    monkeypatch.delenv("LSB_GPU_HOURLY_PRICE", raising=False)

    def go(*flags, status=0):
        path = tmp_path / "run.json"
        args = ["run", "--base-url", fake_llm.url, "--model", "fake", "--requests", "2"]
        assert main([*args, "--output", str(path), "--force", *flags]) == status
        return json.loads(path.read_text())["runs"][0]

    return go


def test_cli_prints_and_saves_cost(saved_run, capsys):
    run = saved_run("--gpu-hourly-price", "0.5")
    summary = run["summary"]
    assert run["settings"]["gpu_hourly_price"] == 0.5
    expected = 0.5 / (summary["output_tokens_per_s"] * 3600) * 1e6
    assert summary["cost_per_1m_output_tokens"] == pytest.approx(expected)
    assert f"Cost           {expected:.4f} per 1M output tokens" in capsys.readouterr().out


def test_price_from_environment(saved_run, monkeypatch):
    monkeypatch.setenv("LSB_GPU_HOURLY_PRICE", "0.25")
    assert saved_run()["settings"]["gpu_hourly_price"] == 0.25
    assert saved_run("--gpu-hourly-price", "0.5")["settings"]["gpu_hourly_price"] == 0.5
    # As in a copy of .env.example.
    monkeypatch.setenv("LSB_GPU_HOURLY_PRICE", "")
    assert saved_run()["settings"]["gpu_hourly_price"] is None


def test_cli_omits_cost(saved_run, fake_llm, capsys):
    assert saved_run()["summary"]["cost_per_1m_output_tokens"] is None
    fake_llm.failures = ["http-500"] * 2
    failed = saved_run("--gpu-hourly-price", "0.5", status=1)
    assert failed["summary"]["cost_per_1m_output_tokens"] is None
    assert "Cost" not in capsys.readouterr().out


@pytest.mark.parametrize("value", ["-1", "nan", "inf", "cheap"])
def test_cli_rejects_bad_price(value, capsys):
    with pytest.raises(SystemExit):
        main(["run", "--model", "fake", "--gpu-hourly-price", value])
    assert "--gpu-hourly-price" in capsys.readouterr().err
