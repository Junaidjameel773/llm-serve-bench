import argparse
import asyncio
import math
import os
import random
import sys
from collections import Counter
from datetime import UTC, datetime
from importlib.metadata import version
from pathlib import Path

import httpx

from llm_serve_bench.client import StreamError, stream_chat
from llm_serve_bench.compare import load_runs, markdown_table
from llm_serve_bench.prompts import make_prompts
from llm_serve_bench.results import Results, ResultsError, Run, save_results
from llm_serve_bench.runner import LoadResult, run_load
from llm_serve_bench.stats import Summary, summarize
from llm_serve_bench.sweep import Sweep, SweepError, load_sweep


def positive_int(text: str) -> int:
    value = int(text)
    if value < 1:
        raise argparse.ArgumentTypeError(f"must be at least 1, got {value}")
    return value


def price(text: str) -> float:
    value = float(text)
    if not 0 <= value < math.inf:
        raise argparse.ArgumentTypeError(f"must be a number of at least 0, got {text}")
    return value


def auth_headers() -> dict[str, str]:
    api_key = os.environ.get("LSB_API_KEY")
    return {"Authorization": f"Bearer {api_key}"} if api_key else {}


def probe(args: argparse.Namespace) -> int:
    async def send():
        async with httpx.AsyncClient(headers=auth_headers(), timeout=args.timeout) as client:
            return await stream_chat(
                client, args.base_url, args.model, args.prompt, args.max_tokens
            )

    result = asyncio.run(send())
    speed = result.decode_tokens_per_s
    print(f"TTFT           {result.ttft_s * 1000:.1f} ms")
    print(f"Total time     {result.total_s * 1000:.1f} ms")
    print(f"Output tokens  {result.output_tokens}")
    print(f"Decode speed   {f'{speed:.1f} tokens/s' if speed else 'n/a'}")
    return 0


def print_summary(summary: Summary) -> None:
    print(f"Requests       {summary.requests}")
    print(f"Succeeded      {summary.succeeded}")
    print(f"Failed         {summary.requests - summary.succeeded} ({summary.error_rate:.1%})")
    print(f"Duration       {summary.duration_s:.2f} s")
    print(f"Request rate   {summary.requests_per_s:.2f} requests/s")
    print(f"Output speed   {summary.output_tokens_per_s:.1f} tokens/s")
    if summary.cost_per_1m_output_tokens is not None:
        print(f"Cost           {summary.cost_per_1m_output_tokens:.4f} per 1M output tokens")
    print()
    print(f"{'Latency (ms)':<15}{'p50':>10}{'p95':>10}{'p99':>10}")
    for label, p in [
        ("TTFT", summary.ttft_s),
        ("Inter-token", summary.inter_token_s),
        ("Total time", summary.total_s),
    ]:
        cells = [f"{v * 1000:.1f}" for v in (p.p50, p.p95, p.p99)] if p else ["n/a"] * 3
        print(f"{label:<15}" + "".join(f"{cell:>10}" for cell in cells))


def run(args: argparse.Namespace) -> int:
    # Find problems with the output file before spending time on the run.
    if args.output:
        if args.output.is_dir():
            print(f"{args.output} is a directory", file=sys.stderr)
            return 2
        if args.output.exists() and not args.force:
            print(f"{args.output} already exists, use --force to replace it", file=sys.stderr)
            return 2
        try:
            args.output.parent.mkdir(parents=True, exist_ok=True)
        except OSError as exc:
            print(f"cannot create the output directory: {exc}", file=sys.stderr)
            return 2
    elif args.label or args.note:
        print("--label and --note need --output", file=sys.stderr)
        return 2

    # Without a file, the flags describe a sweep with a single combination.
    sweep = Sweep(
        [args.prompt_tokens], [args.output_tokens], [args.concurrency], requests=args.requests
    )
    if args.sweep:
        if not args.output:
            print("--sweep needs --output", file=sys.stderr)
            return 2
        try:
            sweep = load_sweep(args.sweep, defaults=sweep)
        except (OSError, SweepError) as exc:
            print(f"cannot use the sweep file: {exc}", file=sys.stderr)
            return 2

    results = Results(
        created_at=datetime.now(UTC).isoformat(timespec="seconds"),
        tool_version=version("llm-serve-bench"),
        base_url=args.base_url,
        model=args.model,
        label=args.label,
        note=args.note,
        runs=[],
    )
    # A new seed each time, so that a server's prefix cache cannot help a repeated run.
    first_seed = random.randrange(2**32) if args.seed is None else args.seed
    combinations = sweep.combinations()
    for i, (prompt_tokens, output_tokens, concurrency) in enumerate(combinations):
        if args.sweep:
            print(
                f"\n[{i + 1}/{len(combinations)}] prompt {prompt_tokens}, "
                f"output {output_tokens}, concurrency {concurrency}",
                flush=True,
            )
        settings = {
            "concurrency": concurrency,
            "requests": sweep.requests,
            "warmup_requests": sweep.warmup_requests,
            "prompt_tokens": prompt_tokens,
            "output_tokens": output_tokens,
            "ignore_eos": args.ignore_eos,
            # The same seed would repeat the start of the previous combination's prompts.
            "seed": first_seed + i,
            "timeout_s": args.timeout,
            "gpu_hourly_price": args.gpu_hourly_price,
        }
        result = measure(args, settings)
        print_result(result, settings)
        results.runs.append(Run(settings, result))
        if args.output:
            # After every combination, so that an interrupted sweep keeps its finished work.
            try:
                save_results(args.output, results, api_key=os.environ.get("LSB_API_KEY"))
            except OSError as exc:
                print(f"cannot save the results: {exc}", file=sys.stderr)
                return 1
    if args.output:
        print(f"\nSaved to {args.output}")
    return 0 if all(run.result.successes for run in results.runs) else 1


def measure(args: argparse.Namespace, settings: dict) -> LoadResult:
    """Send the warm-up requests, then the measured ones."""
    warmup = settings["warmup_requests"]
    prompts = make_prompts(
        warmup + settings["requests"], settings["prompt_tokens"], settings["seed"]
    )

    def send(batch: list[str]) -> LoadResult:
        return asyncio.run(
            run_load(
                args.base_url,
                args.model,
                batch,
                concurrency=settings["concurrency"],
                max_tokens=settings["output_tokens"],
                ignore_eos=settings["ignore_eos"],
                timeout_s=settings["timeout_s"],
                headers=auth_headers(),
            )
        )

    if warmup:
        send(prompts[:warmup])
    return send(prompts[warmup:])


def print_result(result: LoadResult, settings: dict) -> None:
    print_summary(summarize(result, settings["gpu_hourly_price"]))
    counted = [r.prompt_tokens for r in result.successes if r.prompt_tokens is not None]
    reported = f"{min(counted)} to {max(counted)}" if counted else "not reported"
    short = sum(r.output_tokens < settings["output_tokens"] for r in result.successes)
    print()
    print(f"Prompt tokens  {reported} (target {settings['prompt_tokens']})")
    print(f"Short outputs  {short} (target {settings['output_tokens']} tokens)")
    print(f"Seed           {settings['seed']}")
    for error, count in Counter(result.errors).most_common():
        print(f"{count} x {error.type}: {error.message}", file=sys.stderr)


def compare(args: argparse.Namespace) -> int:
    if args.charts:
        try:
            from llm_serve_bench.charts import save_charts
        except ImportError as exc:
            print(
                f"--charts needs matplotlib ({exc}). In a clone, run: uv sync --extra charts. "
                "Otherwise, install llm-serve-bench[charts] as shown in the README",
                file=sys.stderr,
            )
            return 2
    try:
        names, runs = load_runs([args.base, *args.others])
    except (OSError, ResultsError) as exc:
        print(f"cannot compare: {exc}", file=sys.stderr)
        return 2
    print(markdown_table(names, runs))
    if args.charts:
        try:
            paths = save_charts(args.charts, names, runs)
        except OSError as exc:
            print(f"cannot save the charts: {exc}", file=sys.stderr)
            return 1
        # Not on stdout, so that the table can be redirected to a file.
        print(f"Saved {' and '.join(map(str, paths))}", file=sys.stderr)
    return 0


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(prog="llm-serve-bench")
    parser.add_argument(
        "--version", action="version", version=f"%(prog)s {version('llm-serve-bench')}"
    )
    commands = parser.add_subparsers(dest="command", required=True)

    common = argparse.ArgumentParser(add_help=False)
    common.add_argument(
        "--base-url", default=os.environ.get("LSB_BASE_URL", "http://localhost:8000/v1")
    )
    common.add_argument("--model", default=os.environ.get("LSB_MODEL"))
    common.add_argument(
        "--timeout", type=float, default=60.0, help="seconds without data before failing"
    )

    p = commands.add_parser("probe", parents=[common], help="time a single streaming request")
    p.add_argument("--prompt", default="Explain what a token is in one paragraph.")
    p.add_argument("--max-tokens", type=positive_int, default=64)
    p.set_defaults(func=probe)

    p = commands.add_parser("run", parents=[common], help="run a load test")
    p.add_argument("--concurrency", type=positive_int, default=4, help="requests in flight")
    p.add_argument("--requests", type=positive_int, default=20, help="total requests to send")
    p.add_argument(
        "--prompt-tokens", type=positive_int, default=128, help="approximate prompt length"
    )
    p.add_argument(
        "--output-tokens", type=positive_int, default=64, help="output length to ask for"
    )
    p.add_argument(
        "--ignore-eos",
        action="store_true",
        help="ask the server to generate the full output length, if it supports this",
    )
    p.add_argument("--seed", type=int, help="reuse the prompts of an earlier run")
    p.add_argument(
        "--gpu-hourly-price",
        type=price,
        # The variable is empty in a copy of .env.example.
        default=os.environ.get("LSB_GPU_HOURLY_PRICE") or None,
        metavar="PRICE",
        help="estimate the cost per 1M output tokens from this price",
    )
    p.add_argument("--sweep", type=Path, metavar="FILE", help="run a grid from a TOML file")
    p.add_argument("--output", type=Path, metavar="PATH", help="save the run to a JSON file")
    p.add_argument("--force", action="store_true", help="replace an existing output file")
    p.add_argument("--label", help="short name for the run, such as fp16")
    p.add_argument("--note", help="free text to save, such as hardware and server version")
    p.set_defaults(func=run)

    p = commands.add_parser("compare", help="compare saved runs in a Markdown table")
    p.add_argument("base", type=Path, metavar="BASE", help="results file to compare against")
    p.add_argument("others", type=Path, nargs="+", metavar="FILE", help="other results files")
    p.add_argument("--charts", type=Path, metavar="DIR", help="also save PNG charts here")
    p.set_defaults(func=compare)

    args = parser.parse_args(argv)
    if args.command != "compare" and not args.model:
        parser.error("set --model or LSB_MODEL")
    try:
        return args.func(args)
    except (httpx.HTTPError, httpx.InvalidURL, StreamError) as exc:
        print(f"request failed: {type(exc).__name__}: {exc}", file=sys.stderr)
        return 1
