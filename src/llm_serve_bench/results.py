"""Save load runs to a JSON file and read them back."""

import json
import re
from dataclasses import asdict, dataclass
from pathlib import Path

from llm_serve_bench.client import RequestResult
from llm_serve_bench.runner import LoadResult, RequestError
from llm_serve_bench.stats import summarize

SCHEMA_VERSION = 1


class ResultsError(Exception):
    """The file is not a results file this version can read."""


@dataclass(frozen=True)
class Run:
    settings: dict
    result: LoadResult


@dataclass(frozen=True)
class Results:
    created_at: str
    tool_version: str
    base_url: str
    model: str
    label: str | None
    note: str | None
    runs: list[Run]


def strip_credentials(url: str) -> str:
    """Remove the user info, query and fragment, which are the parts that can hold secrets."""
    # Up to the last "@" of the whole string, so an unusual password cannot slip through.
    url = re.sub(r"^(\w+://)?.*@", r"\1", url)
    return re.split(r"[?#]", url)[0]


def save_results(path: Path, results: Results, api_key: str | None = None) -> None:
    """Overwrites the file. The API key is only used to remove it from error messages."""

    def outcome(o: RequestResult | RequestError) -> dict:
        if isinstance(o, RequestResult):
            return asdict(o)
        # Servers may repeat the key they rejected.
        message = o.message.replace(api_key, "[API key]") if api_key else o.message
        return {"error": {"type": o.type, "message": message}}

    data = {
        "schema_version": SCHEMA_VERSION,
        "created_at": results.created_at,
        "tool_version": results.tool_version,
        "base_url": strip_credentials(results.base_url),
        "model": results.model,
        "label": results.label,
        "note": results.note,
        "runs": [
            {
                "settings": run.settings,
                # For readers of the file. load_results ignores it, as it can be recomputed.
                "summary": asdict(summarize(run.result, run.settings.get("gpu_hourly_price"))),
                "duration_s": run.result.duration_s,
                "requests": [outcome(o) for o in run.result.outcomes],
            }
            for run in results.runs
        ],
    }
    # Replace the file in one step, so stopping a sweep mid-write cannot damage finished work.
    temporary = path.with_name(path.name + ".tmp")
    temporary.write_text(json.dumps(data, indent=2) + "\n", encoding="utf-8")
    temporary.replace(path)


def load_results(path: Path) -> Results:
    """Raises OSError if the file cannot be read, ResultsError if its content is not usable."""
    try:
        data = json.loads(path.read_text(encoding="utf-8"))
    except ValueError as exc:
        raise ResultsError(f"{path}: not a JSON file: {exc}") from exc
    if not isinstance(data, dict) or "schema_version" not in data:
        raise ResultsError(f"{path}: not a results file, schema_version is missing")
    if data["schema_version"] != SCHEMA_VERSION:
        raise ResultsError(
            f"{path}: unknown schema version {data['schema_version']!r}, "
            f"this version of llm-serve-bench reads version {SCHEMA_VERSION}"
        )
    try:
        runs = []
        for run in data["runs"]:
            outcomes = [
                RequestError(**r["error"]) if "error" in r else RequestResult(**r)
                for r in run["requests"]
            ]
            runs.append(Run(run["settings"], LoadResult(outcomes, run["duration_s"])))
        fields = ("created_at", "tool_version", "base_url", "model", "label", "note")
        return Results(**{f: data[f] for f in fields}, runs=runs)
    except (KeyError, TypeError) as exc:
        raise ResultsError(f"{path}: damaged results file: {exc!r}") from exc
