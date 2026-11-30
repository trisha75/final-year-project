from collections import deque
import numpy as np


class SlidingWindowBuffer:
    def __init__(self, window_size: int = 30, stride: int = 10) -> None:
        self.window_size = window_size
        self.stride = stride
        self.frames: deque[np.ndarray] = deque(maxlen=window_size)
        self._step = 0

    def add_frame(self, frame: np.ndarray) -> list[np.ndarray] | None:
        self.frames.append(frame)
        self._step += 1
        if len(self.frames) == self.window_size and self._step >= self.stride:
            self._step = 0
            return list(self.frames)
        return None
