"""Convert segment and frame score arrays to labeled intervals."""

import logging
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
        self.temperature = validate_temperature(temperature)

    def get_segment_labels(
        self, scores, start_times: list[float]
    ) -> dict[str, list[Label]]:
        """
        Given an array of raw segment-level scores, return dict of labels.

        Args:
        - scores (np.ndarray): Array of scores of shape (num_spectrograms, num_species).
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
        for i in range(num_classes):
            if min_score == 0:
                indexes = np.arange(scores.shape[0])
            else:
                indexes = np.where(scores[:, i] >= min_score)[0]

            if len(indexes) > 0:
                labels[names[i]] = [
                    Label(scores[j, i], start_times[j], start_times[j] + spec_duration)
                    for j in indexes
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

    def get_frame_labels(self, frame_map) -> dict[str, list[Label]]:
        """
        Given a frame map, return dict of labels.

        Args:
        - frame_map (np.ndarray): Array of scores of shape (num_frames, num_species).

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

        # Avoid recomputation if called repeatedly on same object
        if self.last_frame_map is not None and id(self.last_frame_map) == id(frame_map):
            return self.labels

        names = self._get_names()
        num_frames, num_classes = frame_map.shape

        fps = self.cfg.train.sed_fps
        min_score = self.cfg.infer.min_score
        segment_len = self.cfg.infer.segment_len

        labels: dict[str, list[Label]] = {}

        # ------------------------------------------------------------------
        # Variable-duration labels
        # ------------------------------------------------------------------
        if segment_len is None:
            for i, name in enumerate(names):
                col = frame_map[:, i]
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
                            e / fps,
                        )
                    )

                labels[name] = class_labels

        else:
            # ------------------------------------------------------------------
            # Fixed-duration labels
            # ------------------------------------------------------------------
            frames_per_segment = int(round(fps * segment_len))
            if frames_per_segment <= 0:
                raise InferenceError("frames_per_segment must be > 0")

            num_segments = (num_frames + frames_per_segment - 1) // frames_per_segment

            # Pool the short final segment separately so padding cannot affect its score.
            complete, tail = divmod(num_frames, frames_per_segment)
            split = complete * frames_per_segment
            windows = frame_map[:split].reshape(
                complete, frames_per_segment, num_classes
            )
            seg_scores = self._pool_windows(windows)
            if tail:
                last = self._pool_windows(frame_map[None, split:, :])
                seg_scores = np.concatenate((seg_scores, last), axis=0)

            # Precompute segment times once
            segment_starts = np.arange(num_segments, dtype=np.float32) * segment_len
            segment_ends = segment_starts + segment_len

            min_score = self.cfg.infer.min_score

            for i, name in enumerate(names):
                scores_i = seg_scores[:, i]
                js = np.flatnonzero(scores_i >= min_score)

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

        self.last_frame_map = cast(Any, frame_map)
        self.labels = cast(Any, labels)
        return labels

    def get_dataframe(
        self,
        score_array,
        frame_map,
        start_times: list[float],
        recording_name: str,
    ):
        """
        Given an array of raw scores, return as a pandas dataframe.

        Args:
        - score_array (np.ndarray): Array of scores of shape (num_spectrograms, num_species).
        - frame_map (np.ndarray, optional): Frame-level scores of shape (num_frames, num_species).
            If provided, uses frame-level labels; otherwise uses segment-level labels.
        - start_times (list[float]): Start time in seconds for each spectrogram.
        - recording_name (str): Name of the recording for the dataframe.

        Returns:
            pd.DataFrame: DataFrame with columns ['recording', 'name', 'start_time', 'end_time', 'score']
                containing all detected species segments.
        """
        import pandas as pd

        if frame_map is None:
            labels = self.get_segment_labels(score_array, start_times)
        else:
            labels = self.get_frame_labels(frame_map)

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
