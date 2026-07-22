import pytest

from simulator.memory_pool import MemoryPool, OutOfMemoryError


def test_allocate_and_release_roundtrip():
    pool = MemoryPool(num_blocks=4, block_size=16)
    blocks = pool.allocate(2)
    assert pool.num_free == 2
    pool.release(blocks)
    assert pool.num_free == 4


def test_allocate_beyond_capacity_raises():
    pool = MemoryPool(num_blocks=2, block_size=16)
    pool.allocate(2)
    with pytest.raises(OutOfMemoryError):
        pool.allocate(1)


def test_ensure_capacity_grows_incrementally():
    pool = MemoryPool(num_blocks=10, block_size=16)

    class FakeReq:
        blocks: list = []

    req = FakeReq()
    req.blocks = []
    assert pool.ensure_capacity(req, total_tokens=10) is True
    assert len(req.blocks) == 1
    assert pool.ensure_capacity(req, total_tokens=20) is True
    assert len(req.blocks) == 2  # grew by one more block, didn't re-request first


def test_release_request_frees_its_blocks():
    pool = MemoryPool(num_blocks=4, block_size=16)

    class FakeReq:
        pass

    req = FakeReq()
    req.blocks = []
    pool.ensure_capacity(req, total_tokens=32)
    assert pool.num_free == 2
    pool.release_request(req)
    assert pool.num_free == 4
    assert req.blocks == []


def test_leak_causes_pool_exhaustion_under_sustainable_load():
    """Direct reproduction of the 6.15 leak-driven OOM: if completed
    requests' blocks are never released, a workload that should fit
    comfortably in the pool eventually exhausts it."""
    pool = MemoryPool(num_blocks=4, block_size=16)

    class FakeReq:
        pass

    admitted = 0
    for _ in range(10):
        req = FakeReq()
        req.blocks = []
        if pool.ensure_capacity(req, total_tokens=16):
            admitted += 1
        # BUG: never call pool.release_request(req) here, so blocks pile up
        # even though each request only needed capacity transiently.

    # Only as many requests as blocks could ever be admitted; the rest were
    # wrongly refused even though the true concurrent working set is tiny —
    # this is the leak's symptom, not real memory pressure.
    assert admitted == pool.num_blocks
    assert pool.num_free == 0
    with pytest.raises(OutOfMemoryError):
        pool.allocate(1)
