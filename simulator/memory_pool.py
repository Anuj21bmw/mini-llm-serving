"""Fixed-size block-based memory pool simulating paged KV cache in VRAM.

Each request's KV cache is represented as a list of block IDs. Blocks are
allocated on demand (as decode produces more tokens needing cache space) and
must be released back to the pool when a request completes. Failing to
release is the classic leak that causes the pool to appear full under load
that should be sustainable.
"""


class OutOfMemoryError(Exception):
    pass


class MemoryPool:
    def __init__(self, num_blocks: int, block_size: int = 16):
        self.num_blocks = num_blocks
        self.block_size = block_size
        self.free_blocks = list(range(num_blocks))

    @property
    def num_free(self) -> int:
        return len(self.free_blocks)

    @property
    def num_used(self) -> int:
        return self.num_blocks - self.num_free

    def blocks_needed_for_tokens(self, num_tokens: int) -> int:
        return (num_tokens + self.block_size - 1) // self.block_size

    def can_allocate(self, num_blocks: int) -> bool:
        return num_blocks <= self.num_free

    def allocate(self, num_blocks: int) -> list[int]:
        if not self.can_allocate(num_blocks):
            raise OutOfMemoryError(
                f"requested {num_blocks} blocks, only {self.num_free} free"
            )
        allocated = self.free_blocks[:num_blocks]
        self.free_blocks = self.free_blocks[num_blocks:]
        return allocated

    def release(self, block_ids: list[int]) -> None:
        self.free_blocks.extend(block_ids)

    def ensure_capacity(self, request, total_tokens: int) -> bool:
        """Grow a request's block list to cover total_tokens, if possible.

        Returns True if the request now has enough blocks, False if the pool
        couldn't satisfy the growth (caller should keep the request queued).
        """
        needed = self.blocks_needed_for_tokens(total_tokens)
        have = len(request.blocks)
        if have >= needed:
            return True
        grow_by = needed - have
        if not self.can_allocate(grow_by):
            return False
        request.blocks.extend(self.allocate(grow_by))
        return True

    def release_request(self, request) -> None:
        if request.blocks:
            self.release(request.blocks)
            request.blocks = []
