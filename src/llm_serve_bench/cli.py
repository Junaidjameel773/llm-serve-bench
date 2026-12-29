import argparse
import asyncio
import os
import sys

import httpx

from llm_serve_bench.client import RequestResult, StreamError, stream_chat


async def probe(args: argparse.Namespace) -> RequestResult:
    api_key = os.environ.get("LSB_API_KEY")
    headers = {"Authorization": f"Bearer {api_key}"} if api_key else {}
    async with httpx.AsyncClient(headers=headers, timeout=args.timeout) as client:
        return await stream_chat(client, args.base_url, args.model, args.prompt, args.max_tokens)


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(prog="llm-serve-bench")
    commands = parser.add_subparsers(dest="command", required=True)
    p = commands.add_parser("probe", help="time a single streaming request")
    p.add_argument("--base-url", default=os.environ.get("LSB_BASE_URL", "http://localhost:8000/v1"))
    p.add_argument("--model", default=os.environ.get("LSB_MODEL"))
    p.add_argument("--prompt", default="Explain what a token is in one paragraph.")
    p.add_argument("--max-tokens", type=int, default=64)
    p.add_argument(
        "--timeout", type=float, default=60.0, help="seconds without data before failing"
    )
    args = parser.parse_args(argv)
    if not args.model:
        parser.error("set --model or LSB_MODEL")

    try:
        result = asyncio.run(probe(args))
    except (httpx.HTTPError, httpx.InvalidURL, StreamError) as exc:
        print(f"request failed: {type(exc).__name__}: {exc}", file=sys.stderr)
        return 1

    speed = result.decode_tokens_per_s
    print(f"TTFT           {result.ttft_s * 1000:.1f} ms")
    print(f"Total time     {result.total_s * 1000:.1f} ms")
    print(f"Output tokens  {result.output_tokens}")
    print(f"Decode speed   {f'{speed:.1f} tokens/s' if speed else 'n/a'}")
    return 0
