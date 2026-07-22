import pytest

from simulator.continuous_batching import run_continuous_batching
from simulator.memory_pool import MemoryPool, OutOfMemoryError
from simulator.request import Request
from simulator.static_batching import run_static_batching
from simulator.utils import clone_requests


def make_requests():
    return [
        Request(request_id=0, arrival_time=0.0, prompt_len=50, max_new_tokens=10),
        Request(request_id=1, arrival_time=0.0, prompt_len=50, max_new_tokens=200),
        Request(request_id=2, arrival_time=1.0, prompt_len=50, max_new_tokens=15),
        Request(request_id=3, arrival_time=1.0, prompt_len=50, max_new_tokens=180),
    ]


def test_all_requests_finish_in_both_schedulers():
    for scheduler_kwargs, run in [
        ({"batch_size": 2}, run_static_batching),
        ({"max_batch_size": 2}, run_continuous_batching),
    ]:
        result = run(clone_requests(make_requests()), **scheduler_kwargs)
        assert all(r.finish_time is not None for r in result.requests)
        assert all(r.tokens_generated == r.max_new_tokens for r in result.requests)


def test_continuous_batching_has_less_idle_than_static_with_uneven_lengths():
    static_result = run_static_batching(clone_requests(make_requests()), batch_size=2)
    cont_result = run_continuous_batching(clone_requests(make_requests()), max_batch_size=2)
    assert cont_result.gpu_idle_time < static_result.gpu_idle_time


def test_continuous_batching_admission_control_queues_when_pool_full():
    requests = [
        Request(request_id=i, arrival_time=0.0, prompt_len=16, max_new_tokens=5)
        for i in range(5)
    ]
    # Pool only large enough for ~2 requests' worth of blocks at once.
    pool = MemoryPool(num_blocks=2, block_size=16)
    result = run_continuous_batching(requests, max_batch_size=5, memory_pool=pool)
    assert all(r.finish_time is not None for r in result.requests)
    assert pool.num_free == pool.num_blocks  # everything released at the end


def test_leaked_blocks_eventually_raise_oom_under_continuous_batching():
    requests = [
        Request(request_id=i, arrival_time=0.0, prompt_len=16, max_new_tokens=5)
        for i in range(5)
    ]
    pool = MemoryPool(num_blocks=2, block_size=16)
    pool.release_request = lambda request: None  # inject the leak bug

    with pytest.raises(OutOfMemoryError):
        run_continuous_batching(requests, max_batch_size=5, memory_pool=pool)
