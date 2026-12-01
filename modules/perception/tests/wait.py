"""What the package's tests wait with: a condition polled until it holds or its time is up; and a stream whose wait
fails."""

import time
from typing import Callable

import torch


class FailingStream(torch.cuda.Stream):
    """A CUDA stream whose `synchronize` raises."""

    def synchronize(self) -> None:
        raise RuntimeError("the stream failed")


def wait_for(condition: Callable[[], bool], seconds: float = 5.0) -> bool:
    """Whether `condition` came to hold within `seconds`, polled every 2 ms."""
    end: float = time.perf_counter() + seconds
    while time.perf_counter() < end:
        if condition():
            return True
        time.sleep(0.002)
    return condition()
