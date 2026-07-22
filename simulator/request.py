"""Request model: a single inference request moving through the simulator."""

from dataclasses import dataclass, field
from enum import Enum, auto


class RequestState(Enum):
    QUEUED = auto()       # waiting for admission (blocked on memory pool or batch slot)
    PREFILLING = auto()   # currently running its one-shot prefill step
    DECODING = auto()      # generating tokens one at a time
    DONE = auto()


@dataclass
class Request:
    request_id: int
    arrival_time: float
    prompt_len: int
    max_new_tokens: int

    state: RequestState = RequestState.QUEUED
    tokens_generated: int = 0

    # Block references into the paged KV cache pool (Milestone 4). Empty if
    # the simulation being run doesn't use paged memory.
    blocks: list = field(default_factory=list)

    start_time: float | None = None      # when it left the queue and began prefill
    prefill_done_time: float | None = None
    finish_time: float | None = None

    def is_finished(self) -> bool:
        return self.tokens_generated >= self.max_new_tokens

    @property
    def latency(self) -> float | None:
        if self.finish_time is None:
            return None
        return self.finish_time - self.arrival_time

    @property
    def wait_time(self) -> float | None:
        if self.start_time is None:
            return None
        return self.start_time - self.arrival_time
