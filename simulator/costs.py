"""Cost model for prefill and decode steps.

Prefill cost scales with prompt length (processing the whole prompt at once).
Decode cost is a FIXED cost per step, per token generated — it does NOT scale
with how long the sequence has grown. Cumulative decode cost across a full
generation scales with length only because you take more fixed-cost steps,
never because any single step gets more expensive.
"""

PREFILL_COST_PER_TOKEN = 1.0
DECODE_COST_PER_STEP = 4.0  # a decode step is pricier per-token than prefill (memory-bound)


def prefill_cost(prompt_len: int) -> float:
    return PREFILL_COST_PER_TOKEN * prompt_len


def decode_step_cost() -> float:
    # Deliberately takes no arguments: cost must not depend on sequence length.
    return DECODE_COST_PER_STEP
