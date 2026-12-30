import sys

import pytest

from llm_serve_bench.cli import main
from llm_serve_bench.stats import Percentiles, Summary


def summary(speed, ttft_s=0.1):
    ttft = None if ttft_s is None else Percentiles(ttft_s, ttft_s, ttft_s)
    return Summary(1, 1, 1.0, 0.0, {}, 1.0, speed, ttft, None, None)


@pytest.fixture
def charts():
    pytest.importorskip("matplotlib")
    from llm_serve_bench import charts

    return charts


@pytest.fixture
def saved(fake_llm, tmp_path, capsys):
    path = tmp_path / "a.json"
    args = ["run", "--base-url", fake_llm.url, "--model", "fake", "--requests", "2"]
    assert main([*args, "--output", str(path)]) == 0
    capsys.readouterr()  # Skip what run printed.
    return str(path)


def test_writes_png_files_without_a_display(charts, saved, tmp_path, monkeypatch, capsys):
    monkeypatch.delenv("DISPLAY", raising=False)
    monkeypatch.delenv("WAYLAND_DISPLAY", raising=False)
    directory = tmp_path / "new" / "charts"
    assert main(["compare", saved, saved, "--charts", str(directory)]) == 0
    assert sorted(p.name for p in directory.iterdir()) == ["throughput.png", "ttft-p95.png"]
    assert all(p.read_bytes().startswith(b"\x89PNG") for p in directory.iterdir())
    # Only the table goes to stdout.
    assert all(line.startswith("|") for line in capsys.readouterr().out.splitlines())


def test_one_line_per_run_and_one_panel_per_length_pair(charts):
    runs = [
        {(128, 64, 8): summary(30), (128, 64, 1): summary(10), (512, 64, 1): summary(5)},
        {(128, 64, 1): summary(20)},
    ]
    figure = charts.draw(["_a", "$b$"], runs, "Speed (tokens/s)", lambda s: s.output_tokens_per_s)
    short, long = figure.axes
    assert [line.get_xydata().tolist() for line in short.lines] == [[[1, 10], [8, 30]], [[1, 20]]]
    assert [line.get_xydata().tolist() for line in long.lines] == [[[1, 5]]]
    assert short.get_ylabel() == "Speed (tokens/s)"
    assert "128" in short.get_title() and "512" in long.get_title()
    # Matplotlib would hide the first label and read the second as a formula.
    assert [text.get_text() for text in figure.legends[0].get_texts()] == ["_a", "$b$"]


def test_highest_value_is_visible_in_every_panel(charts):
    runs = [{(128, 64, 1): summary(10), (512, 64, 1): summary(1000)}]
    figure = charts.draw(["a"], runs, "Speed", lambda s: s.output_tokens_per_s)
    for panel in figure.axes:
        low, high = panel.get_ylim()
        assert low == 0 and high > 1000


def test_values_that_were_not_measured_are_left_out(charts, tmp_path):
    runs = [{(128, 64, 1): summary(0, ttft_s=None), (128, 64, 2): summary(9, ttft_s=0.2)}]
    figure = charts.draw(["a"], runs, "TTFT", lambda s: s.ttft_s and s.ttft_s.p95)
    assert figure.axes[0].lines[0].get_xydata().tolist() == [[2, 0.2]]
    # Nothing at all to plot must not fail either.
    charts.save_charts(tmp_path, ["a"], [{(128, 64, 1): summary(0, ttft_s=None)}])


def test_unwritable_directory(charts, saved, tmp_path, capsys):
    (tmp_path / "file").write_text("")
    assert main(["compare", saved, saved, "--charts", str(tmp_path / "file")]) == 1
    assert "cannot save the charts" in capsys.readouterr().err


def test_missing_matplotlib(saved, tmp_path, monkeypatch, capsys):
    monkeypatch.delitem(sys.modules, "llm_serve_bench.charts", raising=False)
    monkeypatch.setitem(sys.modules, "matplotlib.figure", None)
    assert main(["compare", saved, saved, "--charts", str(tmp_path / "charts")]) == 2
    message = capsys.readouterr().err
    assert "uv sync --extra charts" in message
    assert "llm-serve-bench[charts]" in message
    assert not (tmp_path / "charts").exists()
