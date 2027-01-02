"""Generate a recording-relative frame map with the optional BirdCODE backend."""

from dataclasses import dataclass
from inspect import signature
import json
import math
from pathlib import Path
from typing import Any, Callable, Mapping, Sequence, TypedDict

import numpy as np

from britekit.core.audio import decode_audio
from britekit.core.exceptions import InferenceError
from britekit.core.frame_grid import frame_count, pool_frames


class BirdCodeDecodeError(InferenceError):
    """The recording could not be decoded for BirdCODE."""


class BirdCodeClassMapping(TypedDict):
    enabled: bool
    labels: list[str]
    aggregation: str | None


@dataclass(frozen=True)
class BirdCodeFrameMap:
    """Scores in requested class order, with independent time and class masks.

    A score is available only when both masks are true at its row and column.
    Unavailable cells contain zero. A zero with both masks true is a valid score.
    """

    scores: np.ndarray
    frame_coverage: np.ndarray
    class_coverage: np.ndarray
    duration_seconds: float | None = None


def _load_local_detector(
    checkpoint: Path,
    output_labels: Sequence[str] | None,
    detector_factory: Callable[..., Any],
):
    """Load the complete local head or select independent prototype groups first."""
    import torch

    config = json.loads((checkpoint / "config.json").read_bytes())
    labels = (
        (checkpoint / "checkpoint/labels.txt").read_text(encoding="utf-8").splitlines()
    )
    if config.get("labels") != labels or len(set(labels)) != len(labels):
        raise InferenceError("BirdCODE configuration and checkpoint labels disagree")
    if config["encoder"]["type"] != "audioprotopnet_frame":
        raise InferenceError(
            "Local BirdCODE inference requires an AudioProtoPNet checkpoint"
        )
    backbone = checkpoint / "convnext-config.json"
    if not backbone.is_file():
        raise InferenceError("BirdCODE requires a local ConvNeXt configuration")
    requested = set(output_labels) if output_labels is not None else None
    if requested is not None and (not requested or requested - set(labels)):
        raise InferenceError(
            "BirdCODE requested labels are empty or absent from checkpoint"
        )
    state = torch.load(
        checkpoint / "checkpoint/best_model.pt",
        map_location="cpu",
        weights_only=True,
        mmap=True,
    )
    state = state.get("model_state_dict", state)
    weight = state["classifier.weight"]
    bias = state["classifier.bias"]
    prototypes = state["encoder.prototype_vectors"]
    if (
        weight.ndim != 2
        or weight.shape[0] != len(labels)
        or weight.shape[1] == 0
        or bias.shape != (len(labels),)
        or prototypes.ndim != 4
        or prototypes.shape[0] != weight.numel()
        or config["encoder"]["num_prototypes"] != prototypes.shape[0]
    ):
        raise InferenceError("Unexpected BirdCODE classifier or prototype dimensions")
    if requested is not None:
        # Preserve checkpoint order and avoid copying the full head for global inference.
        indices = torch.tensor(
            [i for i, label in enumerate(labels) if label in requested]
        )
        prototype_indices = (
            indices[:, None] * weight.shape[1] + torch.arange(weight.shape[1])
        ).flatten()
        state["classifier.weight"] = weight.index_select(0, indices)
        state["classifier.bias"] = bias.index_select(0, indices)
        state["encoder.prototype_vectors"] = prototypes.index_select(
            0, prototype_indices
        )
        labels = [labels[i] for i in indices.tolist()]
        config["labels"] = labels
        config["encoder"]["num_prototypes"] = len(prototype_indices)
    detector = detector_factory(config, labels=labels, backbone_config_path=backbone)
    detector.pooling_temperature = float(config.get("pooling_temperature", 1.0))
    detector.load_state_dict(state, strict=True)
    return detector


def _load_detector(
    checkpoint: Path,
    device: str,
    output_labels: Sequence[str] | None = None,
    detector_factory: Callable[..., Any] | None = None,
):
    if detector_factory is not None:
        return (
            _load_local_detector(checkpoint, output_labels, detector_factory)
            .eval()
            .to(device)
        )

    try:
        from sound_event_detection.models import FrameDetector
    except ModuleNotFoundError as exc:
        if exc.name != "sound_event_detection":
            raise
        raise InferenceError(
            "BirdCODE requires the optional Earth Species Project "
            "sound-event-detection package."
        ) from exc

    if output_labels is not None:
        from sound_event_detection.models.frame_detector import (
            create_detector_from_config,
        )

        if (
            "backbone_config_path"
            not in signature(create_detector_from_config).parameters
        ):
            raise InferenceError(
                "BirdCODE requires the patched loader with local ConvNeXt support"
            )
        return (
            _load_local_detector(checkpoint, output_labels, create_detector_from_config)
            .eval()
            .to(device)
        )

    loader = FrameDetector.from_checkpoint_dir
    model_dir = checkpoint / "checkpoint"
    detector_config = checkpoint / "config.json"
    backbone_config = checkpoint / "convnext-config.json"
    if backbone_config.is_file():
        if "backbone_config_path" not in signature(loader).parameters:
            raise InferenceError(
                "This BirdCODE bundle requires sound-event-detection with "
                "local ConvNeXt configuration support."
            )
        detector = loader(
            model_dir, detector_config, backbone_config_path=backbone_config
        )
    else:
        detector = loader(model_dir, detector_config)
    return detector.eval().to(device)


def _resample_audio(
    audio: np.ndarray, rate: int, target_rate: int
) -> tuple[np.ndarray, float]:
    # Keep BirdCODE's resampling settings and the original duration for edge clipping.
    duration = len(audio) / rate
    if len(audio) and rate != target_rate:
        import librosa

        audio = librosa.resample(
            y=audio,
            orig_sr=rate,
            target_sr=target_rate,
            scale=True,
            res_type="kaiser_best",
        )
    return np.ascontiguousarray(audio, dtype=np.float32), duration


class BirdCodePredictor:
    """Score audio using a local BirdCODE snapshot and a supplied class mapping.

    By default the detector comes from Earth Species Project's
    `sound-event-detection` package. For a local AudioProtoPNet bundle, pass
    `detector_factory(config, *, labels, backbone_config_path)` to construct a
    compatible detector without that package. BriteKit loads its weights and
    moves it to the requested device.

    `class_codes` determines the output column order, and
    `class_mapping` is the regional mapping's `classes` object. Pass
    `output_labels` to select independent classifier/prototype groups before
    model construction; omit it to load the full checkpoint. Selection keeps
    upstream label order and leaves the files on disk unchanged.
    """

    def __init__(
        self,
        checkpoint: Path | str,
        class_codes: Sequence[str],
        class_mapping: Mapping[str, BirdCodeClassMapping],
        *,
        device: str = "cpu",
        batch_size: int = 1,
        frame_rate: float = 4.0,
        output_labels: Sequence[str] | None = None,
        detector_factory: Callable[..., Any] | None = None,
    ) -> None:
        if batch_size < 1:
            raise ValueError("BirdCODE batch size must be positive")
        frame_count(0, frame_rate)
        self._detector = _load_detector(
            Path(checkpoint), device, output_labels, detector_factory
        )
        self._device = device
        self._batch_size = batch_size
        self.frame_rate = frame_rate
        self.class_codes = tuple(class_codes)

        self._labels = list(self._detector.labels)
        label_indexes = {label: i for i, label in enumerate(self._labels)}
        self._direct_columns: list[int] = []
        self._direct_sources: list[int] = []
        self._maximum: list[tuple[int, list[int]]] = []
        self._class_coverage = np.zeros(len(self.class_codes), dtype=bool)
        for column, code in enumerate(self.class_codes):
            entry = class_mapping.get(code)
            if entry is None or not entry["enabled"]:
                continue
            try:
                sources = [label_indexes[label] for label in entry["labels"]]
            except KeyError as exc:
                raise InferenceError(
                    f"BirdCODE checkpoint is missing label {exc} for {code}"
                ) from exc
            if entry["aggregation"] == "direct" and len(sources) == 1:
                self._direct_columns.append(column)
                self._direct_sources.append(sources[0])
            elif entry["aggregation"] == "maximum" and len(sources) > 1:
                self._maximum.append((column, sources))
            else:
                raise InferenceError(f"Invalid BirdCODE aggregation for {code}")
            self._class_coverage[column] = True

        self._sample_rate = int(self._detector.sample_rate)
        self._native_rate = float(self._detector.frame_rate)
        self._window_samples = round(self._detector.window_duration * self._sample_rate)
        self._window_frames = round(self._detector.window_duration * self._native_rate)
        # The upstream 50% overlap stitches exactly on the native frame grid
        # when a half window contains whole samples and whole native frames.
        if (
            self._window_samples <= 0
            or self._window_frames < 4
            or self._window_samples % 2
            or self._window_frames % 2
            or not math.isclose(
                self._window_samples / self._sample_rate,
                self._window_frames / self._native_rate,
            )
        ):
            raise InferenceError("BirdCODE windows do not support exact half overlaps")

    def get_frame_map(
        self,
        recording_path: Path | str,
        *,
        start_seconds: float = 0.0,
        recording_duration_sec: float | None = None,
        decoded_audio: tuple[np.ndarray, int] | None = None,
    ) -> BirdCodeFrameMap:
        """Return uncalibrated scores on the same grid as Predictor.

        Row i starts at i / frame_rate. Both duration and the first eligible
        row use Predictor's nearest-frame rounding. BirdCODE crops at the
        requested sample and pools only the actual audio within each bin.
        Pass Predictor's decoded duration when combining maps to ensure the
        same row count even when the decoders round resampled lengths differently.
        Pass channel-first PCM from decode_audio to share a decode with another model.
        """
        first_frame = frame_count(start_seconds, self.frame_rate)
        try:
            samples, rate = (
                decode_audio(recording_path) if decoded_audio is None else decoded_audio
            )
            audio, duration = _resample_audio(
                samples.mean(axis=0), rate, self._sample_rate
            )
        except (OSError, RuntimeError, ValueError) as exc:
            raise BirdCodeDecodeError(
                f"BirdCODE could not decode recording {recording_path}: {exc}"
            ) from exc
        grid_duration = (
            duration if recording_duration_sec is None else recording_duration_sec
        )
        count = frame_count(grid_duration, self.frame_rate)
        scores = np.zeros((count, len(self.class_codes)), dtype=np.float32)
        frame_coverage = np.zeros(count, dtype=bool)
        sample = round(start_seconds * self._sample_rate)
        start = sample / self._sample_rate
        end = min(duration, grid_duration, len(audio) / self._sample_rate)
        if first_frame < count and start < end:
            native = self._predict_padded(audio[sample:])
            pooled, frame_coverage = pool_frames(
                native,
                self._native_rate,
                self.frame_rate,
                count,
                first_frame,
                start,
                end,
            )
            scores[:, self._direct_columns] = pooled[:, self._direct_sources]
            for column, sources in self._maximum:
                scores[:, column] = pooled[:, sources].max(axis=1)
        return BirdCodeFrameMap(
            scores, frame_coverage, self._class_coverage.copy(), duration
        )

    def _predict_padded(self, audio: np.ndarray) -> np.ndarray:
        # Pad to an exact end of BirdCODE's window schedule. Its runner would
        # otherwise drop a partial native frame when it trims its own padding.
        hop = self._window_samples // 2
        extra_hops = (max(0, len(audio) - self._window_samples) + hop - 1) // hop
        padded_length = self._window_samples + extra_hops * hop
        if padded_length > len(audio):
            audio = np.pad(audio, (0, padded_length - len(audio)))
        result = self._detector.run(
            audio[None, :],
            batch_size=self._batch_size,
            device=self._device,
            overlap=0.5,
        )
        expected_frames = self._window_frames + extra_hops * (self._window_frames // 2)
        if (
            result.predictions.shape != (1, expected_frames, len(self._labels))
            or list(result.class_names) != self._labels
            or not math.isclose(result.frame_rate, self._native_rate)
        ):
            raise InferenceError(
                "BirdCODE returned an unexpected frame or class layout"
            )
        return result.predictions[0]
