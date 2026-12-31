"""Project BirdNET+ Preview 3.1 segment scores onto a recording frame grid."""

from dataclasses import dataclass
import math
from pathlib import Path
from typing import Mapping, Sequence

import librosa
import numpy as np
import torch

from britekit.core.audio import decode_audio
from britekit.core.exceptions import InferenceError
from britekit.core.frame_grid import frame_count, pool_frames

_SAMPLE_RATE = 32_000
_SEGMENT_SECONDS = 3
_SEGMENT_SAMPLES = _SEGMENT_SECONDS * _SAMPLE_RATE


class BirdNetDecodeError(InferenceError):
    """The recording could not be decoded for BirdNET."""


@dataclass(frozen=True)
class BirdNetFrameMap:
    """Scores in requested class order, with independent time and class masks."""

    scores: np.ndarray
    frame_coverage: np.ndarray
    class_coverage: np.ndarray
    duration_seconds: float | None = None


class BirdNetPredictor:
    """Run a local BirdNET+ Preview 3.1 TorchScript checkpoint.

    Supply the enabled class codes and their zero-based BirdNET label indices
    from the matching label catalog. Codes absent from the index map have no
    BirdNET coverage. The class_codes sequence determines output column order.
    """

    def __init__(
        self,
        checkpoint: Path | str,
        class_codes: Sequence[str],
        class_indices: Mapping[str, int | Sequence[int]],
        *,
        label_count: int,
        device: str = "cpu",
        batch_size: int = 1,
        frame_rate: float = 4.0,
        overlap_seconds: float = 0.0,
        overlap_pooling: str = "probability",
    ) -> None:
        if overlap_pooling not in ("probability", "logit"):
            raise ValueError("BirdNET overlap_pooling must be probability or logit")
        self.overlap_pooling = overlap_pooling
        if batch_size < 1:
            raise ValueError("BirdNET batch size must be positive")
        if label_count < 1:
            raise ValueError("BirdNET label count must be positive")
        if (
            not math.isfinite(overlap_seconds)
            or not 0 <= overlap_seconds < _SEGMENT_SECONDS
        ):
            raise ValueError(
                "BirdNET overlap must be at least 0 and less than 3 seconds"
            )
        self._hop_samples = _SEGMENT_SAMPLES - round(overlap_seconds * _SAMPLE_RATE)
        if self._hop_samples <= 0:
            raise ValueError("BirdNET overlap must leave at least one sample per hop")
        self.overlap_seconds = (_SEGMENT_SAMPLES - self._hop_samples) / _SAMPLE_RATE
        frame_count(0, frame_rate)
        self.frame_rate = frame_rate
        self.class_codes = tuple(class_codes)
        self._batch_size = batch_size
        self._label_count = label_count
        self._device = torch.device(device)
        self._class_coverage = np.array(
            [code in class_indices for code in self.class_codes], dtype=bool
        )
        sources: list[int] = []
        direct_sources = []
        maxima = []
        for column, code in enumerate(self.class_codes):
            if code in class_indices:
                mapped = class_indices[code]
                indices = (
                    [mapped] if isinstance(mapped, (int, np.integer)) else list(mapped)
                )
                if not indices or any(not 0 <= i < label_count for i in indices):
                    raise InferenceError(
                        f"Invalid BirdNET label index for {code}: {mapped}"
                    )
                first = len(sources)
                sources.extend(indices)
                direct_sources.append(first)
                if len(indices) > 1:
                    maxima.append((column, slice(first, len(sources))))
        self._direct_sources = direct_sources
        self._maxima = maxima

        try:
            self._model = torch.jit.load(
                str(checkpoint), map_location=self._device
            ).eval()
        except (OSError, ValueError, RuntimeError) as exc:
            raise InferenceError(
                f"Could not load BirdNET checkpoint {checkpoint}: {exc}"
            ) from exc
        self._sources = torch.tensor(sources, device=self._device, dtype=torch.long)

    def get_frame_map(
        self,
        recording_path: Path | str,
        *,
        start_seconds: float = 0.0,
        recording_duration_sec: float | None = None,
        decoded_audio: tuple[np.ndarray, int] | None = None,
    ) -> BirdNetFrameMap:
        """Return native probabilities on the same recording grid as Predictor.

        BirdNET scores three-second segments. For each grid bin, average the
        covering probabilities (default) or their logits, weighted by real
        audio overlap. Logit pooling converts back to probabilities before
        class mapping and preserves single-window scores. The final segment
        is zero-padded for inference as needed.
        Pass decoded channel-first PCM to share a decode, and the main
        predictor's recording duration to match row counts.
        """
        first_frame = frame_count(start_seconds, self.frame_rate)
        try:
            samples, rate = (
                decode_audio(recording_path) if decoded_audio is None else decoded_audio
            )
            duration = samples.shape[-1] / rate
        except (OSError, RuntimeError, ValueError) as exc:
            raise BirdNetDecodeError(
                f"BirdNET could not decode recording {recording_path}: {exc}"
            ) from exc

        grid_duration = (
            duration if recording_duration_sec is None else recording_duration_sec
        )
        count = frame_count(grid_duration, self.frame_rate)
        scores = np.zeros((count, len(self.class_codes)), dtype=np.float32)
        frame_coverage = np.zeros(count, dtype=bool)
        start_sample = round(start_seconds * _SAMPLE_RATE)
        start = start_sample / _SAMPLE_RATE
        end = min(duration, grid_duration)
        if first_frame < count and start < end:
            try:
                audio = samples.mean(axis=0, dtype=np.float32)
                if rate != _SAMPLE_RATE:
                    audio = librosa.resample(
                        audio, orig_sr=rate, target_sr=_SAMPLE_RATE, res_type="soxr_hq"
                    )
            except (OSError, RuntimeError, ValueError) as exc:
                raise BirdNetDecodeError(
                    f"BirdNET could not prepare recording {recording_path}: {exc}"
                ) from exc

            end = min(end, len(audio) / _SAMPLE_RATE)
            if start < end:
                segments = self._predict_segments(audio[start_sample:])
                pooled, frame_coverage = pool_frames(
                    segments,
                    _SAMPLE_RATE / self._hop_samples,
                    self.frame_rate,
                    count,
                    first_frame,
                    start,
                    end,
                    window_duration=_SEGMENT_SECONDS,
                    logit_pooling=self.overlap_pooling == "logit"
                    and self.overlap_seconds > 0,
                )
                scores[:, self._class_coverage] = pooled[:, self._direct_sources]
                for column, group in self._maxima:
                    scores[:, column] = pooled[:, group].max(axis=1)
        return BirdNetFrameMap(
            scores, frame_coverage, self._class_coverage.copy(), duration
        )

    def _predict_segments(self, audio: np.ndarray) -> np.ndarray:
        hop = self._hop_samples
        segment_count = 1 + (max(0, len(audio) - _SEGMENT_SAMPLES) + hop - 1) // hop
        scores = np.empty((segment_count, self._sources.numel()), dtype=np.float32)
        with torch.inference_mode():
            for first in range(0, segment_count, self._batch_size):
                stop = min(first + self._batch_size, segment_count)
                batch = audio[first * hop : (stop - 1) * hop + _SEGMENT_SAMPLES]
                expected = (stop - first - 1) * hop + _SEGMENT_SAMPLES
                if len(batch) < expected:
                    batch = np.pad(batch, (0, expected - len(batch)))
                if hop == _SEGMENT_SAMPLES:
                    windows = batch.reshape(-1, _SEGMENT_SAMPLES)
                else:
                    windows = np.lib.stride_tricks.sliding_window_view(
                        batch, _SEGMENT_SAMPLES
                    )[::hop].copy()
                predictions, _ = self._model(torch.from_numpy(windows).to(self._device))
                if predictions.shape != (stop - first, self._label_count):
                    raise InferenceError(
                        f"Unexpected BirdNET output shape {tuple(predictions.shape)}; "
                        f"expected {(stop - first, self._label_count)}"
                    )
                scores[first:stop] = (
                    predictions.index_select(1, self._sources).float().cpu().numpy()
                )
        return scores
