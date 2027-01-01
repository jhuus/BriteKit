"""Recording-relative frame grid shared by inference backends."""

import math

import numpy as np
from scipy.special import expit, logit

from britekit.core.exceptions import InferenceError


def frame_count(duration: float, frame_rate: float) -> int:
    """Match Predictor's nearest-frame rounding, with ties rounded to even."""
    if not math.isfinite(frame_rate) or frame_rate <= 0:
        raise InferenceError(f"Invalid fps value: {frame_rate}")
    if not math.isfinite(duration) or duration < 0:
        raise InferenceError(f"Invalid recording duration: {duration}")
    frames = duration * frame_rate
    # A true half-frame time can multiply back to just above or below the tie.
    # Compare in seconds so a genuinely earlier or later sample stays distinct.
    half = math.floor(frames) + 0.5
    return round(half if half / frame_rate == duration else frames)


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
    logit_pooling: bool = False,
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
        if logit_pooling:
            # Transform only the native windows that can contribute to this block.
            first_source = max(0, int(first_native[0]) - previous)
            stop = int(first_native[-1]) + math.ceil(native_rate / frame_rate) + 1
            values = native[first_source:stop].astype(np.float64)
            np.clip(values, 1e-7, 1 - 1e-7, out=values)
            logit(values, out=values)
            contributors = np.zeros(len(indexes), dtype=np.int32)
            last_source = np.zeros(len(indexes), dtype=np.int64)
        for offset in range(-previous, math.ceil(native_rate / frame_rate) + 1):
            source = first_native + offset
            overlap = np.minimum(right, start + (source + 1) / native_rate + extension)
            overlap -= np.maximum(left, start + source / native_rate)
            valid = (overlap > 0) & (source >= 0) & (source < len(native))
            duration = overlap[valid]
            if logit_pooling:
                contributors[valid] += 1
                last_source[valid] = source[valid]
                values_for_bins = values[source[valid] - first_source]
            else:
                values_for_bins = native[source[valid]]
            weighted[valid] += values_for_bins * duration[:, None]
            weights[valid] += duration
        available = weights > 0
        if logit_pooling:
            single = contributors == 1
            scores[indexes[single]] = native[last_source[single]]
            mixed = contributors > 1
            scores[indexes[mixed]] = expit(weighted[mixed] / weights[mixed, None])
        else:
            scores[indexes[available]] = weighted[available] / weights[available, None]
        coverage[indexes] = available
    return scores, coverage
