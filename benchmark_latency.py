"""
Measure the two required numbers from the brief:
  - latency: ms/image for predict.py, on this device
  - (cost-per-image is a back-of-envelope calc, printed at the end -- edit
    the assumptions for your own hardware/cloud pricing)

Usage:
    python benchmark_latency.py data/real/photo1.jpg --runs 30
"""

from __future__ import annotations

import argparse
import platform
import statistics
import sys
import time
from pathlib import Path

sys.path.insert(0, str(Path(__file__).parent))
from predict import predict  # noqa: E402


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("image", help="path to a sample image")
    ap.add_argument("--runs", type=int, default=30)
    ap.add_argument("--warmup", type=int, default=3)
    args = ap.parse_args()

    print(f"Device: {platform.processor() or platform.machine()} "
          f"({platform.system()} {platform.release()})")

    # Warm-up runs: first call pays for model loading + library init (lazy
    # CNN load, JIT-ish numpy warm caches) -- exclude that from the
    # per-image latency number, since a real server/app loads the model once.
    for _ in range(args.warmup):
        predict(args.image)

    times_ms = []
    for _ in range(args.runs):
        t0 = time.perf_counter()
        predict(args.image)
        times_ms.append((time.perf_counter() - t0) * 1000)

    times_ms.sort()
    mean = statistics.mean(times_ms)
    median = statistics.median(times_ms)
    p95 = times_ms[int(0.95 * len(times_ms)) - 1]

    print(f"\nRuns: {args.runs} (after {args.warmup} warm-up calls, model already loaded)")
    print(f"mean   : {mean:.1f} ms/image")
    print(f"median : {median:.1f} ms/image")
    print(f"p95    : {p95:.1f} ms/image")

    print("\n--- Cost-per-image (edit assumptions for your setup) ---")
    print("On-device (phone/laptop): effectively $0 -- no server, no network round trip.")
    cpu_hour_cost = 0.04  # rough small cloud-CPU-instance $/hour, edit as needed
    images_per_hour = 3600 / (mean / 1000)
    cost_per_1k = cpu_hour_cost / images_per_hour * 1000
    print(f"Cloud CPU server assumption: ${cpu_hour_cost:.2f}/hr instance, "
          f"{images_per_hour:,.0f} images/hr at {mean:.1f} ms/image")
    print(f"  -> ~${cost_per_1k:.4f} per 1,000 images "
          f"(~${cost_per_1k * 1000:.2f} per 1,000,000 images), compute only.")


if __name__ == "__main__":
    main()
