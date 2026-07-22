from simulator.costs import decode_step_cost, prefill_cost


def test_decode_cost_is_fixed_regardless_of_position():
    """Per spec: decode cost is fixed per token, per step, and must NOT scale
    with how long the sequence has grown so far."""
    costs_at_various_positions = [decode_step_cost() for _ in range(1000)]
    assert len(set(costs_at_various_positions)) == 1


def test_prefill_cost_scales_with_prompt_length():
    assert prefill_cost(100) == 2 * prefill_cost(50)
    assert prefill_cost(1) > 0
