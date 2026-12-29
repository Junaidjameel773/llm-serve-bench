"""Plot saved runs against concurrency. Needs matplotlib, from the `charts` extra."""

from collections.abc import Callable
from pathlib import Path

# Not pyplot, so that no display is needed.
from matplotlib.figure import Figure

from llm_serve_bench.compare import Combination
from llm_serve_bench.stats import Summary

# Eight colors that stay distinct with color blindness, in a fixed order.
COLORS = ["#257de0", "#f47230", "#00b894", "#f2a600", "#ee7fac", "#008a17", "#6a4ce2", "#ec4647"]
# Seven, so that a color and marker pair only repeats after 56 runs.
MARKERS = ["o", "s", "^", "D", "v", "P", "X"]


def draw(
    names: list[str],
    runs: list[dict[Combination, Summary]],
    ylabel: str,
    value: Callable[[Summary], float | None],
) -> Figure:
    """One panel per pair of prompt and output length, with one line per run."""
    lengths = sorted({(prompt, output) for run in runs for prompt, output, _ in run})
    figure = Figure(figsize=(max(6, 4.5 * len(lengths)), 4.5), layout="constrained")
    panels = figure.subplots(1, len(lengths), sharey=True, squeeze=False)[0]
    handles = {}
    for panel, pair in zip(panels, lengths, strict=True):
        ticks = set()
        for i, run in enumerate(runs):
            measured = {c[2]: value(s) for c, s in run.items() if c[:2] == pair}
            # A combination where every request failed has no latency.
            points = sorted((x, y) for x, y in measured.items() if y is not None)
            if not points:
                continue
            ticks.update(x for x, _ in points)
            (handles[i],) = panel.plot(
                *zip(*points, strict=True),
                color=COLORS[i % len(COLORS)],
                marker=MARKERS[i % len(MARKERS)],
                linewidth=2,
                markersize=7,
            )
        panel.set_xscale("log", base=2)
        panel.set_xticks(sorted(ticks), [str(x) for x in sorted(ticks)])
        panel.minorticks_off()
        panel.set_title(f"Prompt {pair[0]}, output {pair[1]} tokens", fontsize=10)
        panel.set_xlabel("Concurrency (requests in flight)")
        panel.grid(axis="y", color="#dddddd", linewidth=0.8)
        panel.set_axisbelow(True)
        panel.spines[["top", "right"]].set_visible(False)
    # After all lines are drawn, as this fixes the top of the shared axis too.
    panels[0].set_ylim(bottom=0)
    panels[0].set_ylabel(ylabel)
    if handles:
        # The labels are set afterwards, as matplotlib hides those starting with an underscore.
        order = sorted(handles)
        legend = figure.legend(
            [handles[i] for i in order],
            [str(i) for i in order],
            loc="outside lower center",
            ncols=min(len(order), 4),
            frameon=False,
        )
        for i, text in zip(order, legend.get_texts(), strict=True):
            # A dollar sign in a label is not the start of a formula.
            text.set_parse_math(False)
            text.set_text(names[i])
    return figure


def save_charts(
    directory: Path, names: list[str], runs: list[dict[Combination, Summary]]
) -> list[Path]:
    """Replaces charts from an earlier call. Raises OSError if a file cannot be written."""
    directory.mkdir(parents=True, exist_ok=True)
    charts = {
        "throughput.png": draw(
            names, runs, "Output speed (tokens/s)", lambda s: s.output_tokens_per_s
        ),
        "ttft-p95.png": draw(
            names, runs, "p95 TTFT (ms)", lambda s: s.ttft_s and s.ttft_s.p95 * 1000
        ),
    }
    paths = []
    for name, figure in charts.items():
        paths.append(directory / name)
        figure.savefig(paths[-1], dpi=150)
    return paths
