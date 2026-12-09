"""Tiny concurrent load smoke for the API (no task/LLM endpoints by default).

Examples:
    python scripts/load_test.py --requests 100 --concurrency 10
    python scripts/load_test.py --path /ready --requests 50 --concurrency 5

Task endpoints are intentionally excluded by default: each takes ~60s on
local CPU, so load-testing them needs a deliberate, separate decision —
use --path /api/v1/tasks/async or /api/v1/query only with a test corpus
and async worker running.
"""

import argparse
import math
import statistics
import time
from concurrent.futures import ThreadPoolExecutor

import httpx


def _percentile(values, percent):
    ordered = sorted(values)
    rank = (percent / 100.0) * (len(ordered) - 1)
    low = math.floor(rank)
    high = math.ceil(rank)
    if low == high:
        return ordered[int(rank)]
    fraction = rank - low
    return ordered[low] * (1 - fraction) + ordered[high] * fraction


def main() -> None:
    parser = argparse.ArgumentParser(description="Concurrent HTTP load smoke test.")
    parser.add_argument("--base-url", default="http://127.0.0.1:8000")
    parser.add_argument("--path", default="/health")
    parser.add_argument("--requests", type=int, default=50)
    parser.add_argument("--concurrency", type=int, default=5)
    parser.add_argument("--timeout", type=float, default=30.0)
    args = parser.parse_args()

    url = f"{args.base_url.rstrip('/')}{args.path}"

    def one() -> tuple[float, bool]:
        started = time.perf_counter()
        try:
            with httpx.Client(trust_env=False, proxy=None, timeout=args.timeout) as client:
                response = client.get(url)
            return (time.perf_counter() - started) * 1000.0, response.status_code < 400
        except httpx.HTTPError:
            return (time.perf_counter() - started) * 1000.0, False

    started_all = time.perf_counter()
    with ThreadPoolExecutor(max_workers=args.concurrency) as pool:
        results = list(pool.map(lambda _i: one(), range(args.requests)))
    elapsed = time.perf_counter() - started_all

    latencies = [ms for ms, _ok in results]
    ok = sum(1 for _ms, success in results if success)
    print(f"url={url}")
    print(f"requests={args.requests} ok={ok} failed={args.requests - ok}")
    print(f"elapsed_s={elapsed:.2f} throughput_rps={args.requests / elapsed:.2f}")
    print(
        "latency_ms "
        f"mean={statistics.fmean(latencies):.1f} "
        f"p50={_percentile(latencies, 50):.1f} "
        f"p95={_percentile(latencies, 95):.1f}"
    )


if __name__ == "__main__":
    main()
