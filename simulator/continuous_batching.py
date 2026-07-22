"""Continuous batching scheduler: requests join/leave the running batch at
the granularity of individual decode steps. As soon as a request finishes it
is evicted and its slot (and, if using paged memory, its KV cache blocks) is
immediately available to a newly admitted request — no waiting for stragglers.

Optionally backed by a MemoryPool for paged KV cache allocation with
admission control: a request only becomes eligible to run once the pool can
give it blocks for its current token count; it stays QUEUED otherwise.
"""

from .costs import decode_step_cost, prefill_cost
from .memory_pool import MemoryPool, OutOfMemoryError
from .request import Request, RequestState
from .static_batching import SimResult


def run_continuous_batching(
    requests: list[Request],
    max_batch_size: int,
    memory_pool: MemoryPool | None = None,
) -> SimResult:
    pending = sorted(requests, key=lambda r: r.arrival_time)
    queue: list[Request] = list(pending)
    running: list[Request] = []
    clock = 0.0
    total_idle = 0.0
    finished_count = 0

    def try_admit():
        """Pull requests from the queue into the running batch, subject to
        batch-size limit and (if present) memory pool admission control."""
        i = 0
        while i < len(queue) and len(running) < max_batch_size:
            r = queue[i]
            if r.arrival_time > clock:
                i += 1
                continue
            if memory_pool is not None:
                needed_tokens = r.prompt_len + 1  # at least room for prefill + first token
                if not memory_pool.ensure_capacity(r, needed_tokens):
                    i += 1
                    continue  # pool full: stays queued (admission control)
            queue.pop(i)
            running.append(r)
            r.start_time = clock
            r.state = RequestState.PREFILLING

    try_admit()

    while running or queue:
        if not running:
            # Nobody runnable yet (all blocked on arrival time or memory) —
            # jump the clock forward to the next arrival and retry.
            clock = max(clock, min(r.arrival_time for r in queue))
            try_admit()
            if not running:
                # Nothing runnable and nothing running to eventually free
                # capacity: the pool is exhausted and stuck (e.g. a block
                # leak) rather than just transiently full.
                raise OutOfMemoryError(
                    f"{len(queue)} request(s) queued but memory pool cannot "
                    f"admit any of them ({memory_pool.num_free if memory_pool else 'n/a'} free blocks) "
                    "and no running request remains to release capacity"
                )
            continue

        # Prefill is a separate, one-shot phase per request. Requests newly
        # admitted this round prefill together as one batched step, so the
        # step costs as long as the most expensive prefill in it (not the
        # sum) — mirroring how a real batched forward pass parallelizes.
        prefilling = [r for r in running if r.state == RequestState.PREFILLING]
        if prefilling:
            clock += max(prefill_cost(r.prompt_len) for r in prefilling)
            for r in prefilling:
                r.prefill_done_time = clock
                r.state = RequestState.DECODING
                if memory_pool is not None:
                    memory_pool.ensure_capacity(r, r.prompt_len + 1)

        step_cost = decode_step_cost()
        idle_slots = max_batch_size - len(running)
        total_idle += idle_slots * step_cost

        finished_this_step = []
        for r in running:
            r.tokens_generated += 1
            if memory_pool is not None:
                memory_pool.ensure_capacity(r, r.prompt_len + r.tokens_generated)

            if r.is_finished():
                r.state = RequestState.DONE
                r.finish_time = clock + step_cost
                finished_this_step.append(r)

        clock += step_cost

        for r in finished_this_step:
            running.remove(r)
            if memory_pool is not None:
                memory_pool.release_request(r)
            finished_count += 1

        try_admit()

    return SimResult(total_time=clock, gpu_idle_time=total_idle, requests=pending)
