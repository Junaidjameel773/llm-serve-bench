"""Read a sweep file: a grid of settings to run one after another."""

import tomllib
from dataclasses import dataclass, fields, replace
from itertools import product
from pathlib import Path


class SweepError(Exception):
    """The sweep file is not usable."""


@dataclass(frozen=True)
class Sweep:
    prompt_tokens: list[int]
    output_tokens: list[int]
    concurrency: list[int]
    # Per combination.
    requests: int
    warmup_requests: int = 0

    def combinations(self) -> list[tuple[int, int, int]]:
        """(prompt_tokens, output_tokens, concurrency), with concurrency changing fastest."""
        return list(product(self.prompt_tokens, self.output_tokens, self.concurrency))


def is_int(value: object, minimum: int) -> bool:
    # TOML booleans arrive as bool, which is a kind of int in Python.
    return type(value) is int and value >= minimum


def load_sweep(path: Path, defaults: Sweep) -> Sweep:
    """Fields missing from the file are taken from `defaults`.

    Raises OSError if the file cannot be read, SweepError if its content is not valid.
    """
    try:
        data = tomllib.loads(path.read_text(encoding="utf-8"))
    except ValueError as exc:
        raise SweepError(f"{path}: not a TOML file: {exc}") from exc

    known = [f.name for f in fields(Sweep)]
    for name, value in data.items():
        if name not in known:
            raise SweepError(f"{path}: unknown field {name!r}, expected one of {', '.join(known)}")
        if name in ("requests", "warmup_requests"):
            minimum = 1 if name == "requests" else 0
            if not is_int(value, minimum):
                raise SweepError(f"{path}: {name} must be a whole number of at least {minimum}")
        elif not (isinstance(value, list) and value and all(is_int(v, 1) for v in value)):
            raise SweepError(f"{path}: {name} must be a list of whole numbers of at least 1")
        elif len(set(value)) < len(value):
            raise SweepError(f"{path}: {name} contains a value twice")

    sweep = replace(defaults, **data)
    # Otherwise the results would claim a concurrency that was never reached.
    if sweep.requests < max(sweep.concurrency):
        raise SweepError(
            f"{path}: requests is {sweep.requests}, "
            f"but must be at least the highest concurrency, {max(sweep.concurrency)}"
        )
    return sweep
