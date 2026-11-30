"""Recording-relative frame grid shared by inference backends."""

import math

import numpy as np

from britekit.core.exceptions import InferenceError


def frame_count(duration: float, frame_rate: float) -> int:
    """Match Predictor's nearest-frame rounding, with ties rounded to even."""
    if not math.isfinite(frame_rate) or frame_rate <= 0:
        raise InferenceError(f"Invalid fps value: {frame_rate}")
    if not math.isfinite(duration) or duration < 0:
        raise InferenceError(f"Invalid recording duration: {duration}")
    return round(duration * frame_rate)


def pool_frames(
    native: np.ndarray,
    native_rate: float,
    frame_rate: float,
    count: int,
    first_frame: int,
    start: float,
    end: float,
    *,
    window_duration: float | None = None,
) -> tuple[np.ndarray, np.ndarray]:
    """Average uniformly spaced scores by their real-audio overlap with grid bins."""
    hop = 1 / native_rate
    extension = 0.0 if window_duration is None else window_duration - hop
    previous = math.ceil(extension * native_rate)
    scores = np.zeros((count, native.shape[1]), dtype=np.float32)
    coverage = np.zeros(count, dtype=bool)
    # Bound the temporary score buffers even for long field recordings.
    for first in range(first_frame, count, 4096):
        indexes = np.arange(first, min(count, first + 4096))
        left = np.maximum(indexes / frame_rate, start)
        right = np.minimum((indexes + 1) / frame_rate, end)
        first_native = np.floor((left - start) * native_rate).astype(np.int64)
        weights = np.zeros(len(indexes), dtype=np.float64)
        weighted = np.zeros((len(indexes), native.shape[1]), dtype=np.float64)
        for offset in range(-previous, math.ceil(native_rate / frame_rate) + 1):
            source = first_native + offset
            overlap = np.minimum(right, start + (source + 1) / native_rate + extension)
            overlap -= np.maximum(left, start + source / native_rate)
            valid = (overlap > 0) & (source >= 0) & (source < len(native))
            duration = overlap[valid]
            weighted[valid] += native[source[valid]] * duration[:, None]
            weights[valid] += duration
        available = weights > 0
        scores[indexes[available]] = weighted[available] / weights[available, None]
        coverage[indexes] = available
    return scores, coverage
