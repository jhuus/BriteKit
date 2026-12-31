"""Convert segment and frame score arrays to labeled intervals."""

import logging
import math
from typing import Any, cast

import numpy as np
from scipy.special import logsumexp

from britekit.core.base_config import BaseConfig
from britekit.core.exceptions import InferenceError

DEFAULT_TEMPERATURE: float | None = None


def validate_temperature(temperature: float | None) -> float | None:
    if temperature is None:
        return None
    if not np.isfinite(temperature) or temperature <= 0:
        raise ValueError("temperature must be finite and positive")
    return temperature


class Label:
    def __init__(self, score: float, start_time: float, end_time: float) -> None:
        self.score = score
        self.start_time = start_time
        self.end_time = end_time

    def __str__(self) -> str:
        return f"score={self.score:.3f}, start={self.start_time:.2f}, end={self.end_time:.2f}"


class ScoreLabeler:
    """Turn model scores into labels without loading a model or decoding audio."""

    def __init__(
        self,
        cfg: BaseConfig,
        class_names: list[str],
        class_codes: list[str],
        class_alt_names: list[str],
        class_alt_codes: list[str],
        temperature: float | None = DEFAULT_TEMPERATURE,
    ) -> None:
        self.cfg = cfg
        self.class_names: list[str] | None = class_names
        self.class_codes: list[str] | None = class_codes
        self.class_alt_names: list[str] | None = class_alt_names
        self.class_alt_codes: list[str] | None = class_alt_codes
        self.last_frame_map: Any = None
        self.labels: Any = None
        self._last_timing: tuple | None = None
        self.temperature = validate_temperature(temperature)

    def get_segment_labels(
        self,
        scores,
        start_times: list[float],
        *,
        recording_duration: float | None = None,
    ) -> dict[str, list[Label]]:
        """
        Given an array of raw segment-level scores, return dict of labels.

        Args:
        - scores (np.ndarray): Array of scores of shape (num_spectrograms, num_species).
        - recording_duration: Decoded audio length in seconds, excluding padding.
        - start_times (list[float]): Start time in seconds for each spectrogram.

        Returns:
            dict[str, list]: Dictionary mapping species names to lists of Label objects.
                Each Label contains (score, start_time, end_time) for detected segments.
        """
        assert self.class_names is not None

        labels: dict[str, list] = {}  # name -> [(score, start_time, end_time)]
        if scores is None or len(scores) == 0:
            return labels

        # Validate input dimensions
        if len(scores.shape) != 2:
            raise InferenceError(f"Scores must be 2D array, got shape {scores.shape}")

        if scores.shape[1] != len(self.class_names):
            raise InferenceError(
                f"Number of classes in scores ({scores.shape[1]}) must match number of class names ({len(self.class_names)})"
            )

        names = self._get_names()

        # ensure labels are sorted by name/code before start_time,
        # which is useful when inspecting label files during testing
        num_classes = scores.shape[1]
        spec_duration = self.cfg.audio.spec_duration
        min_score = self.cfg.infer.min_score
        limit = math.inf if recording_duration is None else recording_duration
        for i in range(num_classes):
            if min_score == 0:
                indexes = np.arange(scores.shape[0])
            else:
                indexes = np.where(scores[:, i] >= min_score)[0]

            if len(indexes) > 0:
                labels[names[i]] = [
                    Label(
                        scores[j, i],
                        start_times[j],
                        min(start_times[j] + spec_duration, limit),
                    )
                    for j in indexes
                    if start_times[j] < limit
                ]

        return labels

    def _pool_windows(self, windows: np.ndarray) -> np.ndarray:
        """Pool (windows, frames, classes) independently for each window and class."""
        if self.temperature is not None:
            # Preserve normalized LSE for callers explicitly supplying a temperature.
            scaled = np.divide(windows, self.temperature, dtype=np.float32)
            return self.temperature * (
                logsumexp(scaled, axis=1) - np.log(np.float32(windows.shape[1]))
            )
        if windows.shape[1] == 1:
            return windows[:, 0, :]
        # Partition places the runner-up and maximum in the last two positions.
        top = np.partition(windows, -2, axis=1)
        return 0.75 * top[:, -1, :] + 0.25 * top[:, -2, :]

    def _fixed_windows(
        self, frames: np.ndarray, fps: float, length: float
    ) -> np.ndarray:
        """Pool using absolute boundaries so rounding never accumulates."""
        step = float(fps * length)
        if not math.isfinite(step) or step < 1:
            raise InferenceError("A fixed segment must span at least one frame.")
        count, classes = frames.shape
        if not count:
            return np.empty((0, classes))
        if not step.is_integer():
            # Round each absolute boundary on the same grid as frame_count().
            # A short tail may round to the end of the preceding window.
            edges = np.rint(np.arange(math.ceil(count / step)) * step).astype(int)
            edges = np.append(edges[edges < count], count)
            # Keep just one pooled array for long recordings with many classes.
            first = self._pool_windows(frames[None, : edges[1], :])
            pooled = np.empty((len(edges) - 1, classes), dtype=first.dtype)
            pooled[0] = first[0]
            for i in range(1, len(pooled)):
                window = frames[None, edges[i] : edges[i + 1], :]
                pooled[i] = self._pool_windows(window)[0]
            return pooled

        width = int(step)
        complete, tail = divmod(count, width)
        split = complete * width
        pooled = self._pool_windows(frames[:split].reshape(complete, width, classes))
        if tail:
            # Padding must not affect the score of the short final window.
            pooled = np.concatenate(
                (pooled, self._pool_windows(frames[None, split:, :]))
            )
        return pooled

    def get_frame_labels(
        self, frame_map, *, recording_duration: float | None = None
    ) -> dict[str, list[Label]]:
        """
        Given a frame map, return dict of labels.

        Args:
        - frame_map (np.ndarray): Array of scores of shape (num_frames, num_species).
        - recording_duration: Exact decoded length in seconds. Without it,
          the end of the frame grid is the last available boundary.

        Returns:
            dict[str, list]: Dictionary mapping species names to lists of Label objects.
                Each Label contains (score, start_time, end_time) for detected segments.
                Labels are either variable-duration (if segment_len is None) or
                fixed-duration based on cfg.infer.segment_len.
        """
        import numpy as np

        assert self.class_names is not None

        # Validate input dimensions
        if frame_map.ndim != 2:
            raise InferenceError(
                f"Frame map must be 2D array, got shape {frame_map.shape}"
            )

        if frame_map.shape[1] != len(self.class_names):
            raise InferenceError(
                f"Number of classes in frame_map ({frame_map.shape[1]}) "
                f"must match number of class names ({len(self.class_names)})"
            )

        fps = self.cfg.train.sed_fps
        min_score = self.cfg.infer.min_score
        segment_len = self.cfg.infer.segment_len
        timing = (recording_duration, fps, segment_len, min_score)
        if self.last_frame_map is frame_map and self._last_timing == timing:
            return self.labels

        names = self._get_names()
        duration = (
            len(frame_map) / fps if recording_duration is None else recording_duration
        )
        if not math.isfinite(duration) or duration < 0:
            raise InferenceError("Invalid recording duration.")
        # Do not pool scores for padding that starts beyond the recording.
        frames = frame_map[: math.ceil(duration * fps)]

        labels: dict[str, list[Label]] = {}

        # ------------------------------------------------------------------
        # Variable-duration labels
        # ------------------------------------------------------------------
        if segment_len is None:
            for i, name in enumerate(names):
                col = frames[:, i]
                active = col >= min_score

                if not np.any(active):
                    labels[name] = []
                    continue

                # Find contiguous True runs
                diff = np.diff(active.astype(np.int8))
                starts = np.where(diff == 1)[0] + 1
                ends = np.where(diff == -1)[0] + 1

                if active[0]:
                    starts = np.r_[0, starts]
                if active[-1]:
                    ends = np.r_[ends, len(active)]

                class_labels = []
                for s, e in zip(starts, ends):
                    score = np.max(col[s:e])
                    class_labels.append(
                        Label(
                            float(score),
                            s / fps,
                            min(e / fps, duration),
                        )
                    )

                labels[name] = class_labels

        else:
            # ------------------------------------------------------------------
            # Fixed-duration labels
            # ------------------------------------------------------------------
            seg_scores = self._fixed_windows(frames, fps, segment_len)
            boundaries = np.arange(len(seg_scores) + 1, dtype=np.float64) * segment_len
            segment_starts = boundaries[:-1]
            segment_ends = np.minimum(boundaries[1:], duration)
            valid = segment_starts < segment_ends

            for i, name in enumerate(names):
                scores_i = seg_scores[:, i]
                js = np.flatnonzero((scores_i >= min_score) & valid)

                if js.size == 0:
                    labels[name] = []
                    continue

                labels[name] = [
                    Label(
                        float(scores_i[j]),
                        float(segment_starts[j]),
                        float(segment_ends[j]),
                    )
                    for j in js
                ]

        self._last_timing = timing
        self.last_frame_map = cast(Any, frame_map)
        self.labels = cast(Any, labels)
        return labels

    def get_dataframe(
        self,
        score_array,
        frame_map,
        start_times: list[float],
        recording_name: str,
        *,
        recording_duration: float | None = None,
    ):
        """
        Given an array of raw scores, return as a pandas dataframe.

        Args:
        - score_array (np.ndarray): Array of scores of shape (num_spectrograms, num_species).
        - frame_map (np.ndarray, optional): Frame-level scores of shape (num_frames, num_species).
            If provided, uses frame-level labels; otherwise uses segment-level labels.
        - recording_duration: Decoded audio length in seconds, excluding padding.
        - start_times (list[float]): Start time in seconds for each spectrogram.
        - recording_name (str): Name of the recording for the dataframe.

        Returns:
            pd.DataFrame: DataFrame with columns ['recording', 'name', 'start_time', 'end_time', 'score']
                containing all detected species segments.
        """
        import pandas as pd

        if frame_map is None:
            labels = self.get_segment_labels(
                score_array, start_times, recording_duration=recording_duration
            )
        else:
            labels = self.get_frame_labels(
                frame_map, recording_duration=recording_duration
            )

        names = []
        recordings = []
        score_list = []
        start_times = []
        end_times = []
        for name in sorted(labels):
            for label in labels[name]:
                names.append(name)
                recordings.append(recording_name)
                score_list.append(label.score)
                start_times.append(label.start_time)
                end_times.append(label.end_time)

        df = pd.DataFrame()
        df["recording"] = recordings
        df["name"] = names
        df["start_time"] = start_times
        df["end_time"] = end_times
        df["score"] = score_list
        return df

    def _get_names(self) -> list[str]:
        """Return list of names as specifed by cfg.infer.label_field"""
        if self.class_names is None or self.class_codes is None:
            raise InferenceError("Class names and codes not defined")

        names = self.class_names
        if self.cfg.infer.label_field == "codes":
            if None not in self.class_codes:
                names = self.class_codes
        elif self.cfg.infer.label_field == "alt_names":
            if self.class_alt_names is None:
                raise InferenceError("Alt names not available")
            if None not in self.class_alt_names:
                names = self.class_alt_names
        elif self.cfg.infer.label_field == "alt_codes":
            if self.class_alt_codes is None:
                raise InferenceError("Alt codes not available")
            if None not in self.class_alt_codes:
                names = self.class_alt_codes
        elif self.cfg.infer.label_field != "names":
            logging.error(
                f'Invalid label_field option ("{self.cfg.infer.label_field}"). Defaulting to class names.'
            )

        return names
