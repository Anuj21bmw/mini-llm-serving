# Mini LLM Serving Simulator

A discrete-event simulator — not a real model server — of the scheduling and
memory dynamics behind LLM inference serving: static vs. continuous batching,
and paged KV-cache allocation with admission control.

## Layout

- `simulator/request.py` — `Request` object: prompt/generation length, arrival
  time, state machine (queued → prefilling → decoding → done).
- `simulator/costs.py` — cost model. Prefill cost scales with prompt length;
  decode cost is a **fixed cost per step**, independent of how long the
  sequence has grown so far (a common source of bugs — see below).
- `simulator/memory_pool.py` — fixed-size block pool simulating VRAM. Requests
  allocate blocks on demand and must release them on completion.
- `simulator/static_batching.py` — fixed-size batches; a batch can't advance
  to the next one until every request in it (including stragglers) finishes.
- `simulator/continuous_batching.py` — requests join/leave the running batch
  every decode step; optionally backed by a `MemoryPool` for paged KV-cache
  admission control (new requests queue if the pool can't fit them).
- `simulator/workload.py` — Poisson-arrival workload generator with lognormal
  (skewed, non-uniform) prompt/generation length distributions.
- `simulator/run_experiments.py` — CLI tying it all together.

## Running

```bash
python3 -m simulator.run_experiments --all
```

Or individually: `--demo` (idle-time comparison), `--memory` (paged
allocation + admission control; add `--leak` to inject the classic
forgot-to-release bug and watch it OOM), `--load-sweep` (throughput/latency
vs. arrival rate for both schedulers).

## Tests

```bash
python3 -m pytest tests/ -v
```

Covers: decode cost is position-independent (the "common bug" from the spec),
prefill cost scales with prompt length, memory pool allocate/release
round-tripping, admission control correctly queuing under pressure, and a
direct reproduction of the leak-driven OOM (blocks never released → pool
exhausts under a load that should be sustainable).

## What the experiments show

**Idle time.** With uneven generation lengths and a batch size smaller than
the request count, static batching wastes ~88% of its total time with
finished requests idling for stragglers; continuous batching's idle time is
close to zero because finished requests are evicted immediately and replaced.

**Paged memory + admission control.** A workload that fits comfortably in a
64-block pool completes cleanly, ending with all blocks freed. Patching
`release_request` into a no-op (simulating the classic "forgot to free on
completion" bug) reproduces the leak-driven OOM directly: the pool fills up
under load that was otherwise sustainable, and new requests can never be
admitted since nothing is ever freed.

**Load sweep.** At low arrival rates both schedulers perform similarly
(nothing is contending for the batch). As load increases, continuous
batching's throughput and latency advantage grows — it never leaves a slot
idle waiting for a straggler, so it packs more useful decode work into the
same wall-clock time. Note: continuous batching pays each newly-admitted
request's prefill cost individually (real systems do this too), so under
workloads with very large prompts relative to generation length, static
batching's amortized per-batch prefill can occasionally come out ahead —
worth trying `prompt_len_mean` vs. `gen_len_mean` variations to see the
crossover.
