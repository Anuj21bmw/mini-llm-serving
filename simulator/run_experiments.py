"""CLI entry point tying together all milestones:

  --demo        small fixed workload, static vs continuous idle-time comparison
  --memory      paged memory pool + admission control demo (with a deliberate
                leak toggle to reproduce the OOM failure mode from 6.15)
  --load-sweep  workload generator at increasing arrival rates, throughput /
                latency comparison between static and continuous batching
"""

import argparse

from .continuous_batching import run_continuous_batching
from .memory_pool import MemoryPool, OutOfMemoryError
from .request import Request
from .static_batching import run_static_batching
from .utils import clone_requests
from .workload import generate_workload


def demo_idle_time():
    print("=== Static vs Continuous Batching: GPU idle time ===")
    # Deliberately uneven generation lengths so some requests finish early
    # and, under static batching, must idle waiting for the straggler.
    requests = [
        Request(request_id=0, arrival_time=0.0, prompt_len=50, max_new_tokens=10),
        Request(request_id=1, arrival_time=0.0, prompt_len=50, max_new_tokens=200),
        Request(request_id=2, arrival_time=1.0, prompt_len=50, max_new_tokens=15),
        Request(request_id=3, arrival_time=1.0, prompt_len=50, max_new_tokens=180),
    ]

    static_result = run_static_batching(clone_requests(requests), batch_size=2)
    cont_result = run_continuous_batching(clone_requests(requests), max_batch_size=2)

    print(f"Static batching:     total_time={static_result.total_time:.1f}  "
          f"idle_time={static_result.gpu_idle_time:.1f}  "
          f"avg_latency={static_result.avg_latency:.1f}")
    print(f"Continuous batching: total_time={cont_result.total_time:.1f}  "
          f"idle_time={cont_result.gpu_idle_time:.1f}  "
          f"avg_latency={cont_result.avg_latency:.1f}")
    reduction = 100 * (1 - cont_result.gpu_idle_time / static_result.gpu_idle_time) \
        if static_result.gpu_idle_time else 0
    print(f"Idle time reduction from continuous batching: {reduction:.1f}%")


def demo_memory(leak: bool = False):
    print(f"\n=== Paged memory pool + admission control (leak={leak}) ===")
    requests = generate_workload(
        num_requests=40, arrival_rate=2.0, prompt_len_mean=100, gen_len_mean=64, seed=1
    )
    pool = MemoryPool(num_blocks=64, block_size=16)

    if not leak:
        result = run_continuous_batching(clone_requests(requests), max_batch_size=16, memory_pool=pool)
        print(f"Completed without OOM. total_time={result.total_time:.1f}  "
              f"free_blocks_at_end={pool.num_free}/{pool.num_blocks}")
        return

    # Simulate the classic leak: patch release_request to a no-op so
    # completed requests never give their blocks back.
    pool.release_request = lambda request: None  # type: ignore
    try:
        run_continuous_batching(clone_requests(requests), max_batch_size=16, memory_pool=pool)
        print("Completed (unexpectedly) without hitting the leak's effect.")
    except OutOfMemoryError as e:
        print(f"OOM as expected from the leak: {e}")
        print(f"free_blocks_at_failure={pool.num_free}/{pool.num_blocks}")


def load_sweep():
    print("\n=== Load sweep: throughput & latency, static vs continuous ===")
    print(f"{'rate':>6} | {'static thr':>10} {'static lat':>10} | "
          f"{'cont thr':>10} {'cont lat':>10}")
    for rate in [0.005, 0.02, 0.05, 0.1, 0.2, 0.5]:
        requests = generate_workload(
            num_requests=200, arrival_rate=rate, prompt_len_mean=40, gen_len_mean=150, seed=42
        )
        static_result = run_static_batching(clone_requests(requests), batch_size=8)
        cont_result = run_continuous_batching(clone_requests(requests), max_batch_size=8)
        print(f"{rate:6.3f} | {static_result.throughput:10.3f} {static_result.avg_latency:10.1f} | "
              f"{cont_result.throughput:10.3f} {cont_result.avg_latency:10.1f}")


def main():
    parser = argparse.ArgumentParser(description="Mini LLM Serving Simulator")
    parser.add_argument("--demo", action="store_true", help="static vs continuous idle-time demo")
    parser.add_argument("--memory", action="store_true", help="paged memory + admission control demo")
    parser.add_argument("--leak", action="store_true", help="use with --memory to simulate a block leak")
    parser.add_argument("--load-sweep", action="store_true", help="throughput/latency at increasing load")
    parser.add_argument("--all", action="store_true", help="run everything")
    args = parser.parse_args()

    if not any([args.demo, args.memory, args.load_sweep, args.all]):
        args.all = True

    if args.demo or args.all:
        demo_idle_time()
    if args.memory or args.all:
        demo_memory(leak=args.leak)
        if args.all:
            demo_memory(leak=True)
    if args.load_sweep or args.all:
        load_sweep()


if __name__ == "__main__":
    main()
