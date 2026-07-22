"""Static batching scheduler: fixed batch size, all requests in a batch must
finish (reach max_new_tokens) before the next batch starts. Requests that
finish generating early still occupy their slot doing nothing (idle) until
the whole batch is done — this "wasted" time is the metric we care about.
"""

from dataclasses import dataclass

from .costs import decode_step_cost, prefill_cost
from .request import Request, RequestState


@dataclass
class SimResult:
    total_time: float
    gpu_idle_time: float  # sum, across requests, of time spent finished-but-waiting
    requests: list[Request]

    @property
    def throughput(self) -> float:
        n = len(self.requests)
        return n / self.total_time if self.total_time > 0 else 0.0

    @property
    def avg_latency(self) -> float:
        lat = [r.latency for r in self.requests if r.latency is not None]
        return sum(lat) / len(lat) if lat else 0.0


def run_static_batching(requests: list[Request], batch_size: int) -> SimResult:
    """Requests are grouped into fixed-size batches in arrival order. A batch
    doesn't start until the previous one fully completes (including waiting
    for its slowest / straggler request).
    """
    clock = 0.0
    total_idle = 0.0
    pending = sorted(requests, key=lambda r: r.arrival_time)

    for batch_start in range(0, len(pending), batch_size):
        batch = pending[batch_start : batch_start + batch_size]

        # Batch can't start before the last request in it has arrived.
        clock = max(clock, max(r.arrival_time for r in batch))

        batch_start_time = clock
        for r in batch:
            r.start_time = batch_start_time
            r.state = RequestState.PREFILLING

        # Prefill: each request pays its own prefill cost, but since this is
        # a simulated batch executing as one step, the batch's prefill phase
        # takes as long as the most expensive prefill in it.
        prefill_time = max(prefill_cost(r.prompt_len) for r in batch)
        clock += prefill_time
        for r in batch:
            r.prefill_done_time = clock
            r.state = RequestState.DECODING

        # Decode: step through until every request in the batch has produced
        # all of its tokens. Each step costs a fixed amount; a request that
        # finished early just idles for the remaining steps.
        max_new = max(r.max_new_tokens for r in batch)
        for step in range(max_new):
            step_cost = decode_step_cost()
            for r in batch:
                if r.tokens_generated < r.max_new_tokens:
                    r.tokens_generated += 1
                else:
                    total_idle += step_cost  # finished, but batch hasn't moved on
            clock += step_cost

        for r in batch:
            r.state = RequestState.DONE
            r.finish_time = clock

    return SimResult(total_time=clock, gpu_idle_time=total_idle, requests=pending)
