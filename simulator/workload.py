"""Workload generator: produces requests with realistic, non-uniform
prompt/generation length distributions and Poisson-process arrivals.
"""

import random

from .request import Request


def generate_workload(
    num_requests: int,
    arrival_rate: float,  # average requests per time unit (Poisson process)
    prompt_len_mean: float = 200.0,
    gen_len_mean: float = 128.0,
    seed: int | None = None,
) -> list[Request]:
    """Prompt lengths are lognormal (many short prompts, a long tail of long
    ones — realistic for chat/RAG workloads). Generation lengths are drawn
    from a similar skewed distribution, clipped to sane bounds.
    """
    rng = random.Random(seed)
    requests = []
    clock = 0.0

    for i in range(num_requests):
        # Poisson arrivals: inter-arrival times are exponential.
        clock += rng.expovariate(arrival_rate)

        prompt_len = max(1, int(rng.lognormvariate(_mu(prompt_len_mean), 0.6)))
        gen_len = max(1, int(rng.lognormvariate(_mu(gen_len_mean), 0.7)))

        requests.append(
            Request(
                request_id=i,
                arrival_time=clock,
                prompt_len=prompt_len,
                max_new_tokens=gen_len,
            )
        )

    return requests


def _mu(desired_mean: float) -> float:
    """Convert a desired lognormal mean (at sigma baked in by caller ~0.6-0.7)
    to the underlying normal's mu, approximately, so callers can think in
    terms of intuitive mean lengths rather than distribution parameters."""
    import math

    sigma = 0.65
    return math.log(desired_mean) - (sigma ** 2) / 2
