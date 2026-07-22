import copy

from .request import Request


def clone_requests(requests: list[Request]) -> list[Request]:
    """Deep-copy requests so the same workload can be replayed through
    multiple schedulers without one run's mutations contaminating another."""
    return [copy.deepcopy(r) for r in requests]
