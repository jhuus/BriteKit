#!/usr/bin/env python3

# Defer some imports to improve initialization performance.
from copy import deepcopy
from functools import partial
import importlib.util
import logging
import os
from typing import Any, Dict, List, Mapping, Optional, Sequence

import numpy as np

from britekit.core.base_config import BaseConfig
from britekit.core.config_loader import get_config
from britekit.core.exceptions import InferenceError
from britekit.core.frame_grid import frame_count
from britekit.core.score_labeler import (
    DEFAULT_TEMPERATURE,
    Label as Label,
    ScoreLabeler,
    validate_temperature,
)
from britekit.core import util

# Combined NumPy and CUDA input cache budget per recording and predictor.
_OVERLAPPING_INPUT_CACHE_BYTES = 64 * 1024**2


def _apply_audio_power(specs, power):
    """Keep the normalized input intact for get_specs()."""
    if power is None or power == 1:
        return specs
    import torch

    if isinstance(specs, np.ndarray):
        return torch.from_numpy(specs).pow(power).numpy()
    return specs.pow(power)


def _compile_openvino(core, path):
    """Allow short batches on legacy fixed-batch exports when possible."""
    model = core.read_model(model=path)
    shape = model.input().partial_shape
    if shape[0].is_dynamic or shape[0].get_length() == 1:
        return core.compile_model(model=model, device_name="CPU")

    try:
        from openvino import opset13

        # Some attention layers export the original batch as a literal.
        # ONNX Reshape with special_zero copies the corresponding input axis.
        for op in model.get_ordered_ops():
            if (
                op.get_type_name() != "Reshape"
                or not op.get_attributes()["special_zero"]
            ):
                continue
            pattern = op.input_value(1).get_node()
            if pattern.get_type_name() != "Constant":
                continue
            dims = pattern.get_data().copy()
            source = op.get_input_partial_shape(0)
            if (
                dims.size
                and dims[0] == shape[0].get_length()
                and len(source)
                and source[0] == shape[0]
            ):
                dims[0] = 0
                op.input(1).replace_source_output(opset13.constant(dims).output(0))

        shape[0] = -1
        model.reshape({0: shape})
        compiled = core.compile_model(model=model, device_name="CPU")
        # Some static reshapes fail only at execution time.
        probe = np.zeros(
            (1, *model.input().partial_shape.get_min_shape()[1:]), dtype=np.float32
        )
        if any(output.shape[0] != 1 for output in compiled(probe).values()):
            raise ValueError("Output batch dimension did not follow the input")
        return compiled
    except Exception:
        logging.debug("Using fixed OpenVINO batch for %s", path, exc_info=True)
        return core.compile_model(model=core.read_model(model=path), device_name="CPU")


class Predictor(ScoreLabeler):
    """
    Given a recording and a model or ensemble of models, provide methods to return scores in several formats.
    """

    _coreml_models: Optional[list] = None
    alternate_channel_model: Optional[int] = None

    def __init__(
        self,
        model_path: str,
        device: Optional[str] = None,
        cfg: Optional[BaseConfig] = None,
        temperature: float | None = DEFAULT_TEMPERATURE,
        audio_overrides: Optional[Mapping[str, Any]] = None,
        alternate_channel_model: Optional[int] = None,
    ):
        """
        Initialize the Predictor with a model or ensemble of models.

        Args:
        - model_path (str): Path to a checkpoint (.ckpt) or ONNX (.onnx) file,
            or a directory containing multiple checkpoint/ONNX files for an ensemble.
        - device (str, optional): Device to use for inference ('cuda', 'cpu', or 'mps').
            If None, automatically selects the best available device.
        - cfg (BaseConfig, optional): If specified, use this config.
        - temperature (float, optional): By default, fixed windows use 75% of the
            highest frame score and 25% of the second highest per class. An explicit
            positive temperature selects normalized log-sum-exp (formerly 0.015).
        - audio_overrides (mapping, optional): Explicit audio settings that take precedence
            over checkpoint metadata.
        - alternate_channel_model: Zero-based model index to score the other
            stereo channel in get_overlapping_scores when available. All other
            models use the preferred channel. None keeps single-channel inference.
        """
        from britekit.core.audio import Audio

        self.temperature = validate_temperature(temperature)
        self.cfg = deepcopy(cfg if cfg is not None else get_config())
        self.audio_overrides = dict(audio_overrides or {})
        self.alternate_channel_model = alternate_channel_model

        self.audio = Audio(cfg=self.cfg)
        self.audio.use_sparse_mel = True
        self.class_names: Optional[List[str]] = None
        self.class_codes: Optional[List[str]] = None
        self.class_alt_names: Optional[List[str]] = None
        self.class_alt_codes: Optional[List[str]] = None

        self.last_frame_map = None
        self._last_timing = None
        self.labels = None
        self.normalized_specs: Optional[np.ndarray] = None
        self.unnormalized_specs: Optional[np.ndarray] = None

        self.device = device or util.get_device()
        if (
            not self.cfg.infer.coreml
            and self.device == "cpu"
            and importlib.util.find_spec("openvino") is not None
        ):
            import openvino as ov

            self.ov = ov
        else:
            self.ov = None

        self._load_models(model_path)
        if not self.ov:
            self._apply_model_config()
            self.audio.set_config(self.cfg)
        if self.ov:
            # Load one ckpt file to get class names and codes,
            # since onnx files don't contain metadata.
            found = False
            for file_path in sorted(os.listdir(model_path)):
                full_path = os.path.join(model_path, file_path)
                if full_path.endswith(".ckpt"):
                    metadata_model = self._load_model(full_path)
                    self._apply_model_config(metadata_model)
                    self.audio.set_config(self.cfg)
                    found = True
                    break

            if not found:
                raise Exception(
                    "No ckpt file found (needed to provide metadata for onnx files)."
                )

        auto_coreml = (
            self.cfg.infer.coreml is None and str(self.device).split(":")[0] == "mps"
        )
        if self.cfg.infer.coreml or auto_coreml:
            from britekit.models.coreml import CoreMLModel, CoreMLUnavailable

            try:
                self._coreml_models = [
                    CoreMLModel(path, model, self.cfg)
                    for path, model in zip(self.model_paths, self.models, strict=True)
                ]
            except CoreMLUnavailable as exc:
                if not auto_coreml:
                    raise
                logging.info("Using PyTorch on MPS. %s", exc)
            else:
                logging.info("Using Core ML for %d model(s)", len(self.models))
        else:
            backend = "OpenVINO" if self.ov else str(self.device).upper()
            logging.info("Using %s for inference", backend)
        self.cfg.infer.coreml = self._coreml_models is not None

        # Create dicts so we can get name given code, alt_name or alt_code
        assert self.class_names is not None
        assert self.class_codes is not None
        assert self.class_alt_names is not None
        assert self.class_alt_codes is not None

        self.code_to_name: dict[str, str] = {}
        self.alt_name_to_name: dict[str, str] = {}
        self.alt_code_to_name: dict[str, str] = {}
        for i in range(len(self.class_names)):
            name = self.class_names[i]
            code = self.class_codes[i]
            alt_name = self.class_alt_names[i]
            alt_code = self.class_alt_codes[i]

            self.code_to_name[code] = name
            self.alt_name_to_name[alt_name] = name
            self.alt_code_to_name[alt_code] = name

    def get_embeddings(self, spec_array):
        """
        Given an array of spectrograms, return the average embeddings using the loaded models.

        Args:
        - spec_array: Spectrograms (numpy array).

        Returns:
            Average embeddings (numpy array).
        """
        combined_embeddings = []
        for i, model in enumerate(self.models):
            model_specs = spec_array
            if getattr(self, "converts_linear", False):
                model_specs = self._prepare_linear_specs(spec_array, i)
            embeddings = model.get_embeddings(model_specs, self.device)
            embeddings = np.asarray(embeddings, dtype=np.float32)
            combined_embeddings.append(embeddings)
            if i > 0:
                assert (
                    embeddings.shape == combined_embeddings[0].shape
                ), "Mismatched embedding shapes"

        # Stack and average
        combined_embeddings = np.stack(combined_embeddings, axis=0)
        average_embeddings = np.mean(combined_embeddings, axis=0)

        return average_embeddings

    def get_block_scores(
        self,
        specs,
        start_times=None,
        audio_duration=None,
        max_models=None,
        audio_power=None,
    ):
        """
        Get scores in array format from the loaded models for the given block of spectrograms.

        For convert_to_db ensembles, specs must be normalized linear features;
        conversion is selected per checkpoint. audio_power, when supplied, is
        applied after selecting each model's representation.

        In mixed ensembles, segment-only models contribute their clip scores
        to each covered frame. Without any SED output the frame map is None.

        Args:
        - specs: Spectrograms.
        - start_times: Start time per spectrogram, in seconds from start of recording.
          This is optional and used with SED models only.

        Returns:
            tuple: A tuple containing:
                - avg_score (np.ndarray): Average scores across all models in the ensemble.
                  Shape is (num_spectrograms, num_classes).
                - avg_frame_map (np.ndarray, optional): Average frame-level scores if using SED models.
                  Shape is (num_frames, num_classes). None if not using SED models.
        """
        frame_maps = []
        segment_only = []
        if self.ov and not getattr(self, "converts_linear", False):
            scores, ov_frame_scores = self._get_openvino_scores(specs, max_models)
            if ov_frame_scores is not None and start_times is not None:
                # SED model with OpenVINO, process frame scores
                if audio_duration is None:
                    audio_duration = self.audio.seconds()

                for segments, frame_scores in zip(scores, ov_frame_scores, strict=True):
                    if frame_scores is None:
                        segment_only.append(segments)
                        continue
                    frame_map = self.to_global_frames(
                        frame_scores,
                        start_times,
                        audio_duration,
                    )
                    frame_maps.append(frame_map)
        else:
            scores = []
            prepared = {}
            for i, model in enumerate(self.models):
                if max_models is not None and i == max_models:
                    break

                model_specs = specs
                preprocess = None
                if self._use_device_conversion():
                    preprocess = partial(
                        self._prepare_linear_specs,
                        model_index=i,
                        audio_power=audio_power,
                    )
                elif getattr(self, "converts_linear", False):
                    settings = self.model_audio_settings[i]
                    key = (
                        settings["convert_to_db"],
                        settings["power"],
                        settings["top_db"],
                        settings.get("db_power", 1.0),
                    )
                    if key not in prepared:
                        prepared[key] = self._prepare_linear_specs(
                            specs, i, audio_power
                        )
                    model_specs = prepared[key]
                if self._coreml_models is not None:
                    segment_scores, frame_scores = self._coreml_models[i].predict(
                        model_specs
                    )
                elif self.ov:
                    segment_scores, frame_scores = self._get_openvino_scores_single(
                        model, model_specs
                    )
                elif preprocess is not None:
                    segment_scores, frame_scores = model.predict(
                        model_specs, self.device, preprocess=preprocess
                    )
                else:
                    segment_scores, frame_scores = model.predict(
                        model_specs, self.device
                    )

                scores.append(segment_scores)

                if frame_scores is None:
                    segment_only.append(segment_scores)
                elif start_times is not None:
                    # SED model, so combine all frame scores into one array
                    if audio_duration is None:
                        audio_duration = self.audio.seconds()

                    frame_map = self.to_global_frames(
                        frame_scores,
                        start_times,
                        audio_duration,
                    )
                    frame_maps.append(frame_map)

        # return the average score across models in the ensemble,
        # and the corresponding start_times (spectrogram start times) in the recording
        if not scores:
            raise InferenceError("No scores generated from models")

        avg_score = np.mean(scores, axis=0)
        if len(frame_maps) == 0:
            avg_frame_map = None
        else:
            # Only mixed ensembles need projection. Preserve None for a
            # segment-only ensemble and give every model one vote per frame.
            for segments in segment_only:
                frame_maps.append(
                    self.to_global_frames(
                        self._segment_frames(segments), start_times, audio_duration
                    )
                )
            avg_frame_map = np.mean(frame_maps, axis=0)

        return avg_score, avg_frame_map

    def get_recording_scores(
        self,
        recording_path: str,
        start_seconds: float = 0,
        *,
        use_loaded_audio: bool = False,
    ):
        """
        Get scores in array format from the loaded models for the given recording.

        Args:
        - recording_path (str): Path to the audio recording file.
        - start_seconds (float): Where to start processing the recording, in seconds from the start.
        - use_loaded_audio (bool): Use the signal already held by ``self.audio``
          instead of decoding ``recording_path`` again. The caller is responsible
          for ensuring that the loaded signal is the requested recording.

        Returns:
            tuple: A tuple containing:
                - avg_score (np.ndarray): Average scores across all models in the ensemble.
                  Shape is (num_spectrograms, num_classes).
                - avg_frame_map (np.ndarray, optional): Average frame-level scores if using SED models.
                  Shape is (num_frames, num_classes). None if not using SED models.
                - start_times (list[float]): Start time in seconds for each spectrogram.
        """
        if not os.path.exists(recording_path):
            raise InferenceError(f'Recording "{recording_path}" not found')

        if not os.path.isfile(recording_path):
            raise InferenceError(f'Recording "{recording_path}" is not a file')

        if not use_loaded_audio:
            self.audio.load(recording_path)
        elif self.audio.signal is None:
            raise InferenceError("No audio signal is loaded")

        # Validate audio duration
        audio_duration = self.audio.seconds()
        if audio_duration <= 0:
            logging.error(f"Invalid audio duration: {audio_duration} seconds")
            return None, None, []

        start_times = self.get_start_times(
            audio_duration, start_seconds, self.cfg.audio.spec_duration
        )
        if getattr(self, "converts_linear", False):
            specs, self.unnormalized_specs = self.audio.get_spectrograms(
                start_times,
                convert_to_db=False,
            )
        else:
            specs, self.unnormalized_specs = self.audio.get_spectrograms(start_times)
        self.normalized_specs = specs

        if specs is None or len(specs) == 0:
            return None, None, []

        if not getattr(self, "converts_linear", False):
            specs = _apply_audio_power(specs, self.cfg.infer.audio_power)
        specs = np.expand_dims(specs, axis=1)  # (N,H,W) -> (N,1,H,W)
        logging.debug("Predictor::get_recording_scores start call to get_block_scores")
        if getattr(self, "converts_linear", False):
            avg_score, avg_frame_map = self.get_block_scores(
                specs, start_times, audio_power=self.cfg.infer.audio_power
            )
        else:
            avg_score, avg_frame_map = self.get_block_scores(specs, start_times)
        logging.debug("Predictor::get_recording_scores finish call to get_block_scores")

        return avg_score, avg_frame_map, start_times

    def get_overlapping_scores(
        self,
        recording_path: str,
        initial_start_times: List[float],
        *,
        return_coverage: bool = False,
        decoded_audio: tuple[np.ndarray, int] | None = None,
    ):
        """
        Score a recording with staggered spectrogram windows, mainly for SED
        models. Each model starts at its assigned offset and advances by
        infer.staggered_hop_seconds, or one window duration when unset.
        For example, suppose initial_start_times = [0, .5, 1.0] and both the
        hop and window duration are 3.0 seconds.
        Then model 1 uses [0, 3, 6, ...], model 2 uses [.5, 3.5, 6.5, ...], model 3 uses
        [1, 4, 7, ...]. After that it wraps using a modulus operator, so model 4 has the same
        start_times as model 1 etc. If a model's last window leaves a
        short uncovered tail, fill it from a separate end-aligned window.

        Args:
        - recording_path (str): Path to the audio recording file.
        - initial_start_times (list(float)): See description above.
        - return_coverage (bool): Also return a boolean mask of frames scored
          by at least one model. All checkpoint classes share this mask.
        - decoded_audio: Optional channel-first PCM and original sample rate.

        Returns:
        - avg_frame_map (np.ndarray, optional): Average frame-level scores. Shape is (num_frames, num_classes).
          With return_coverage=True, a successful result is (avg_frame_map, coverage).
        """
        if not os.path.exists(recording_path):
            raise InferenceError(f'Recording "{recording_path}" not found')

        if not os.path.isfile(recording_path):
            raise InferenceError(f'Recording "{recording_path}" is not a file')

        assert len(initial_start_times) > 0
        alternate_index = self.alternate_channel_model
        alternate = None
        if alternate_index is not None and 0 <= alternate_index < len(self.models):
            self.audio.load(
                recording_path, decoded_audio=decoded_audio, keep_alternate=True
            )
            # Keep the preferred audio intact for callers that reuse it afterwards.
            alternate, self.audio.alternate = self.audio.alternate, None
        elif decoded_audio is None:
            self.audio.load(recording_path)
        else:
            self.audio.load(recording_path, decoded_audio=decoded_audio)

        audio_duration = self.audio.seconds()
        if audio_duration <= 0:
            logging.error(f"Invalid audio duration: {audio_duration} seconds")
            return None

        spec_duration = self.cfg.audio.spec_duration
        configured_hop = getattr(self.cfg.infer, "staggered_hop_seconds", None)
        if configured_hop is None:
            hop = spec_duration
        else:
            if not np.isfinite(configured_hop) or configured_hop < 0.5:
                raise InferenceError("The staggered hop must be at least 0.5 seconds.")
            hop = min(configured_hop, spec_duration)
        frame_maps = []
        coverage = (
            np.zeros(frame_count(audio_duration, self.cfg.train.sed_fps), dtype=bool)
            if return_coverage
            else None
        )
        converts_linear = getattr(self, "converts_linear", False)
        device_conversion = self._use_device_conversion()
        cache_inputs = (
            not converts_linear
            and not self.ov
            and str(self.device).startswith("cuda")
            and len(self.models) > len(initial_start_times)
        )
        if cache_inputs:
            import torch
            from britekit.models.base_model import BaseModel

        def model_input(normalized: np.ndarray) -> np.ndarray:
            if not device_conversion:
                normalized = _apply_audio_power(normalized, self.cfg.infer.audio_power)
            return np.expand_dims(normalized, axis=1)  # (N,H,W) -> (N,1,H,W)

        prepared: dict[
            tuple[float, ...], tuple[np.ndarray, np.ndarray, torch.Tensor]
        ] = {}
        cached_bytes = 0
        specs: np.ndarray | torch.Tensor | None
        for i, model in enumerate(self.models):
            # curr_start is first start_time for this model
            curr_start = initial_start_times[i % len(initial_start_times)]
            start_times = self.get_start_times(
                audio_duration, curr_start, spec_duration, overlap=spec_duration - hop
            )

            # add extra overlap at start of recording for non-first models in each batch;
            # this ensures that all frames in the first segment get a full ensemble;
            # apply to every batch (not just the first) so that a 12-model ensemble
            # scores the same as the average of two 6-model ensembles
            if (
                i % len(initial_start_times) != 0
                and curr_start < spec_duration
                and curr_start > 0
            ):
                # Extend the same hop grid backwards until it covers frame zero.
                leading_windows = int(np.ceil(curr_start / hop))
                start_times = [
                    curr_start - step * hop for step in range(leading_windows, 0, -1)
                ] + start_times

            logging.debug(
                "Predictor::get_overlapping_scores start_times=%s", start_times
            )
            audio = (
                alternate
                if alternate is not None and i == alternate_index
                else self.audio
            )
            # A repeated offset can only reuse inputs from the same channel.
            reuse_input = (
                cache_inputs
                and audio is self.audio
                and isinstance(model, BaseModel)
                and not model.training
            )
            key = tuple(start_times)
            cached_input = prepared.get(key) if reuse_input else None
            if cached_input is not None:
                self.normalized_specs, self.unnormalized_specs, specs = cached_input
            else:
                normalized, unnormalized = self._overlapping_spectrograms(
                    audio, start_times, i, converts_linear, device_conversion
                )
                self.normalized_specs = normalized
                self.unnormalized_specs = unnormalized
                if normalized is None or len(normalized) == 0:
                    # maybe recording is too short given the increment
                    continue

                specs = model_input(normalized)
                if reuse_input and i + len(initial_start_times) < len(self.models):
                    block_size = model.cfg.infer.block_size
                    # Leave large recordings on the existing block-wise upload path.
                    if block_size <= 0 or len(specs) <= block_size:
                        batch_bytes = (
                            normalized.nbytes
                            + unnormalized.nbytes
                            + specs.size * np.dtype(np.float32).itemsize
                        )
                        if cached_bytes + batch_bytes <= _OVERLAPPING_INPUT_CACHE_BYTES:
                            with torch.inference_mode():
                                device_specs = model._ensure_tensor(specs, self.device)
                            prepared[key] = (normalized, unnormalized, device_specs)
                            specs = device_specs
                            cached_bytes += batch_bytes

            frame_scores = self._predict_overlapping_frames(
                model, specs, i, device_conversion
            )
            frame_map = self.to_global_frames(
                frame_scores, start_times, audio_duration, coverage=coverage
            )
            # Use a separate prediction so the original windows keep their
            # batch shape. Only copy scores for frames the model missed.
            if audio_duration >= spec_duration and len(frame_scores):
                fps = self.cfg.train.sed_fps
                window_frames = frame_scores.shape[-1]
                last_start = round(start_times[len(frame_scores) - 1] * fps)
                first_missing = last_start + window_frames
                end_aligned_start = len(frame_map) - window_frames
                if 0 <= end_aligned_start <= first_missing < len(frame_map):
                    normalized, _ = self._overlapping_spectrograms(
                        audio,
                        [end_aligned_start / fps],
                        i,
                        converts_linear,
                        device_conversion,
                    )
                    if normalized is not None and len(normalized):
                        tail = self._predict_overlapping_frames(
                            model, model_input(normalized), i, device_conversion
                        )
                        frame_map[first_missing:] = tail[
                            0, :, first_missing - end_aligned_start :
                        ].T
                        if coverage is not None:
                            coverage[first_missing:] = True
            frame_maps.append(frame_map)

        if len(frame_maps) == 0:
            return None

        average = np.mean(frame_maps, axis=0)
        return average if coverage is None else (average, coverage[: len(average)])

    def _overlapping_spectrograms(
        self, audio, start_times, model_index, converts_linear, device_conversion
    ):
        if not converts_linear:
            return audio.get_spectrograms(start_times)

        settings = self.model_audio_settings[model_index]
        return audio.get_spectrograms(
            start_times,
            convert_to_db=settings["convert_to_db"] and not device_conversion,
            top_db=settings["top_db"],
            db_power=settings.get("db_power", 1.0),
        )

    def _predict_overlapping_frames(self, model, specs, model_index, device_conversion):
        if device_conversion:
            segment_scores, frame_scores = model.predict(
                specs,
                self.device,
                preprocess=lambda block: self._prepare_linear_specs(
                    block, model_index, self.cfg.infer.audio_power
                ),
            )
        elif self._coreml_models is not None:
            segment_scores, frame_scores = self._coreml_models[model_index].predict(
                specs
            )
        elif self.ov:
            segment_scores, frame_scores = self._get_openvino_scores_single(
                model, specs
            )
        else:
            segment_scores, frame_scores = model.predict(specs, self.device)

        if frame_scores is None:
            frame_scores = self._segment_frames(segment_scores)
        return frame_scores

    def _segment_frames(self, segment_scores):
        """Assign each clip's class scores to every frame in its window."""
        frames_per_clip = int(self.cfg.train.sed_fps * self.cfg.audio.spec_duration)
        return np.repeat(segment_scores[:, :, np.newaxis], frames_per_clip, axis=2)

    def get_start_times(self, audio_duration, start_seconds, segment_len, overlap=None):
        """
        Return start offset per spectrogram.

        - audio_duration (float): total audio duration in seconds
        - start_seconds (float): where to start processing the audio (offset in seconds)
        - segment_len (float): length of segments in seconds
        - overlap (float): amount of segment overlap in seconds
        """

        if (audio_duration - start_seconds) <= segment_len:
            return [start_seconds]

        if overlap is None:
            overlap = self.cfg.infer.overlap

        increment = max(0.5, segment_len - overlap)
        min_useful_audio = 1.0  # don't keep segments shorter than this
        max_start = audio_duration - min_useful_audio
        end_offset = max(start_seconds, max_start)
        start_times = util.get_range(start_seconds, end_offset, increment)

        return [t for t in start_times if t <= max_start]

    def get_specs(self):
        return self.normalized_specs, self.unnormalized_specs

    def show_scores(self, scores, frame_map):
        """
        Given an array of raw segment-level scores, log them by descending score.
        If frame_map is specified, use that. Otherwise use scores.

        Args:
        - scores (np.ndarray): Array of scores of shape (num_spectrograms, num_species).
        - frame_map (np.ndarray, optional): Array of scores of shape (num_frames, num_species).
        """
        assert self.class_names is not None

        labels: dict[str, list] = {}  # name -> [(score, start_time, end_time)]
        names = self._get_names()

        # if there is a frame_map, convert it to scores
        if frame_map is not None:
            num_frames = int(self.cfg.train.sed_fps * self.cfg.audio.spec_duration)
            scores = frame_map[:num_frames, :].max(axis=0)
            scores = scores[None, :]  # make the shape (1, num_classes)

        if scores is None or len(scores) == 0:
            return labels

        # ensure labels are sorted by name/code before start_time,
        # which is useful when inspecting label files during testing
        num_classes = scores.shape[1]
        scores = deepcopy(scores[0])
        for i in range(min(num_classes, 10)):
            j = np.argmax(scores)
            logging.info(f"{names[j]}: {scores[j]:.4f}")
            scores[j] = 0

    def save_manifest(self, output_path: str, cfg=None, *, metadata=None):
        """
        Save a YAML file summarizing the inference configuration.
        """
        from pathlib import Path
        import yaml
        from britekit.models.base_model import BaseModel

        # Add class list
        model: BaseModel = self.models[0]
        names = self.class_names
        codes = self.class_codes

        info: Dict[str, Any] = {}
        classes = []
        assert names is not None and codes is not None
        for i, name in enumerate(names):
            classes.append({"name": name, "code": codes[i]})
        info["classes"] = classes

        # Add current inference config
        if cfg is None:
            cfg = self.cfg

        if hasattr(cfg, "audio"):
            info["audio"] = util.cfg_to_pure(cfg.audio)

        if hasattr(cfg, "infer"):
            info["inference"] = util.cfg_to_pure(cfg.infer)
            if self.alternate_channel_model is not None:
                info["inference"].update(
                    alternate_channel_model=self.alternate_channel_model
                )
        if metadata is not None:
            info.update(metadata)

        # Add config per model
        for i, model in enumerate(self.models):
            key = f"model {i + 1}"
            info[key] = {}
            if self.ov:
                info[key]["note"] = "No metadata available when using OpenVINO"
            else:
                info[key]["identifier"] = model.identifier
                info[key]["training_date"] = model.training_date
                info[key]["audio"] = model.training_cfg["audio"]
                info[key]["train"] = model.training_cfg["train"]

        # Write the manifest
        info_str = yaml.dump(info, sort_keys=False)
        info_str = "# Summary of inference run in YAML format\n" + info_str
        with open(Path(output_path) / "manifest.yaml", "w") as out_file:
            out_file.write(info_str)

    def to_global_frames(
        self,
        frame_scores,
        offsets_sec: Sequence[float],
        recording_duration_sec: float,
        *,
        coverage: np.ndarray | None = None,
    ):
        """
        Map overlapping per-spectrogram frame scores onto a global frame grid.
        Use mean rather than max or weighted values.
        Args:
        - frame_scores: (num_specs, num_classes, T_spec) scores in [0, 1].
        - offsets_sec: start time (s) for each spectrogram within the recording.
        - recording_duration_sec: total recording length in seconds.
        - coverage: optional mask to mark in place for frames receiving a score.
        Returns:
            global_frames: (T_global, num_classes) array of scores in [0, 1].
        """
        import numpy as np

        assert (
            frame_scores.ndim == 3
        ), "frame_scores must be (num_specs, num_classes, T_spec)"
        num_specs, num_classes, T_spec = frame_scores.shape

        fps = self.cfg.train.sed_fps
        T_global = frame_count(recording_duration_sec, fps)

        # Handle edge cases
        if num_specs == 0 or T_global == 0:
            return np.zeros((0, num_classes), dtype=np.float32)

        # Map spectrogram offsets (seconds) to global frame indices
        starts = np.rint(np.array(offsets_sec) * fps).astype(np.int64)

        # A contiguous run has exactly one score per covered frame. Skip
        # accumulation and averaging, while still clipping to the recording.
        if (
            frame_scores.dtype == np.float32
            and starts.size >= num_specs
            and np.all(np.diff(starts[:num_specs]) == T_spec)
        ):
            first = int(starts[0])
            g0, g1 = max(0, first), min(T_global, first + num_specs * T_spec)
            result = np.zeros((T_global, num_classes), dtype=np.float32)
            if g0 < g1:
                frames = frame_scores.transpose(0, 2, 1).reshape(
                    num_specs * T_spec, num_classes
                )
                # Adding positive zero matches the accumulator's handling of -0.
                np.add(frames[g0 - first : g1 - first], 0.0, out=result[g0:g1])
                if coverage is not None:
                    coverage[g0:g1] = True
            return result

        # Prepare accumulation buffers (float64 for precision)
        global_scores = np.zeros((T_global, num_classes), dtype=np.float64)
        weights = np.zeros((T_global,), dtype=np.float64)

        # Accumulate
        for k in range(num_specs):
            start = starts[k]

            # Skip chunks entirely outside the global range
            if start >= T_global or start + T_spec <= 0:
                continue

            g0, g1 = max(0, start), min(T_global, start + T_spec)
            t0 = g0 - start
            global_scores[g0:g1] += frame_scores[k, :, t0 : t0 + (g1 - g0)].T
            weights[g0:g1] += 1.0
            if coverage is not None:
                coverage[g0:g1] = True

        # Finalize
        denom = np.clip(weights, 1e-12, None)[:, np.newaxis]
        return (global_scores / denom).astype(np.float32)

    # =============================================================================
    # Private Helper Methods
    # =============================================================================

    def _load_models(self, model_path: str) -> None:
        """Given a checkpoint path or directory, load and return a list of models"""
        self.models = []
        self.model_paths = []
        if not os.path.exists(model_path):
            raise InferenceError(f'Model path "{model_path}" not found')

        if os.path.isfile(model_path):
            if model_path.endswith(".ckpt"):
                self.models.append(self._load_model(model_path).to(self.device))
                self.model_paths.append(model_path)
            else:
                # Cannot specify an onnx file directly, since need a ckpt
                # file to get class names and codes, so need a directory for onnx
                raise InferenceError(f'"{model_path}" does not end with .ckpt')
        else:
            for file_path in sorted(os.listdir(model_path)):
                full_path = os.path.join(model_path, file_path)
                if not os.path.isfile(full_path):
                    continue

                # no exceptions needed in the directory case, since we can ignore irrelevant files
                if self.ov:
                    if full_path.endswith(".onnx"):
                        self.models.append(self._load_model(full_path))
                        self.model_paths.append(full_path)
                elif full_path.endswith(".ckpt"):
                    self.models.append(self._load_model(full_path).to(self.device))
                    self.model_paths.append(full_path)

                if (
                    self.cfg.infer.max_models is not None
                    and len(self.models) == self.cfg.infer.max_models
                ):
                    break

        if not self.models:
            raise InferenceError(f'No models loaded from "{model_path}"')

    def _load_model(self, model_path: str):
        """Given a checkpoint path, load and return a single model"""
        from britekit.models import model_loader

        if model_path.endswith(".ckpt"):
            try:
                model = model_loader.load_from_checkpoint(
                    model_path, apply_training_config=False
                ).eval()
                model.set_config(self.cfg)
                if self.class_names is None:
                    self.class_names = model.train_class_names
                    self.class_codes = model.train_class_codes
                    self.class_alt_names = model.train_class_alt_names
                    self.class_alt_codes = model.train_class_alt_codes

                    # set defaults for missing values (assume name is defined)
                    for i, code in enumerate(self.class_codes):
                        if not code:
                            self.class_codes[i] = self.class_names[i]

                    for i, name in enumerate(self.class_alt_names):
                        if not name:
                            self.class_alt_names[i] = self.class_names[i]

                    for i, code in enumerate(self.class_alt_codes):
                        if not code:
                            self.class_alt_codes[i] = self.class_codes[i]
            except Exception as e:
                raise InferenceError(
                    f"Failed to load model from {model_path}: {str(e)}"
                )

        elif model_path.endswith(".onnx"):
            try:
                core = self.ov.Core()
                model = _compile_openvino(core, model_path)
            except Exception as e:
                raise InferenceError(
                    f"Failed to load ONNX model from {model_path}: {str(e)}"
                )
        else:
            raise InferenceError(f"Unsupported model format: {model_path}")

        return model

    def _apply_model_config(self, config_model=None) -> None:
        """Resolve checkpoint metadata and explicit audio overrides into this Predictor."""
        if config_model is None:
            config_model = self.models[0]
        config_model.apply_training_config(self.cfg)

        for key, value in self.audio_overrides.items():
            if not hasattr(self.cfg.audio, key):
                raise InferenceError(f'Unknown audio configuration option "{key}"')
            setattr(self.cfg.audio, key, value)

        self.model_audio_settings = []
        missing_companions = False
        for index, model in enumerate(self.models):
            metadata = getattr(model, "training_cfg", config_model.training_cfg)
            if self.ov:
                paths = getattr(self, "model_paths", [])
                companion = os.path.splitext(paths[index])[0] + ".ckpt" if paths else ""
                if os.path.isfile(companion):
                    # Companion checkpoints identify each exported model's preprocessing.
                    import torch

                    metadata = torch.load(
                        companion, map_location="cpu", weights_only=False
                    )["training_cfg"]
                else:
                    missing_companions = True
            audio = dict(metadata["audio"])
            audio.setdefault("convert_to_db", False)
            audio.setdefault("db_power", 1.0)
            audio.update(self.audio_overrides)
            self.model_audio_settings.append(audio)
        self.converts_linear = any(
            a["convert_to_db"] for a in self.model_audio_settings
        )
        if self.converts_linear:
            if missing_companions:
                raise InferenceError(
                    "Converted-dB ONNX ensembles require a matching .ckpt for every .onnx"
                )
            feature_keys = (
                "spec_duration",
                "spec_height",
                "spec_width",
                "win_length",
                "n_fft",
                "min_freq",
                "max_freq",
                "sampling_rate",
                "freq_scale",
                "power",
                "mel_norm",
                "log_freq_gain",
            )
            first = self.model_audio_settings[0]
            for audio in self.model_audio_settings:
                if audio.get("decibels", False):
                    raise InferenceError(
                        "Converted-dB ensembles require linear source features (decibels=false)"
                    )
                if audio["convert_to_db"]:
                    from britekit.core.audio_util import validate_db_power

                    try:
                        validate_db_power(audio["db_power"])
                    except ValueError as error:
                        raise InferenceError(str(error)) from error
                for key in feature_keys:
                    if audio.get(key) != first.get(key):
                        raise InferenceError(f"Ensemble linear features differ: {key}")

        for model in self.models:
            if hasattr(model, "set_config"):
                model.set_config(self.cfg)

    def _use_device_conversion(self):
        return (
            getattr(self, "converts_linear", False)
            and not self.ov
            and str(self.device).startswith("cuda")
        )

    def _prepare_linear_specs(self, specs, model_index, audio_power=None):
        import torch
        from britekit.core.audio_util import convert_to_db, convert_to_db_tensor

        settings = self.model_audio_settings[model_index]
        if settings["convert_to_db"]:
            convert = convert_to_db_tensor if torch.is_tensor(specs) else convert_to_db
            specs = convert(
                specs,
                settings["power"],
                settings["top_db"],
                db_power=settings.get("db_power", 1.0),
            )
        return _apply_audio_power(specs, audio_power)

    def _get_openvino_scores(self, specs, max_models=None):
        scores = []
        frame_scores_list = []
        for i, model in enumerate(self.models):
            if max_models is not None and i == max_models:
                break
            segments, frames = self._get_openvino_scores_single(model, specs)
            scores.append(segments)
            # Preserve correspondence with scores even for segment-only models.
            frame_scores_list.append(frames)
        if all(frames is None for frames in frame_scores_list):
            return scores, None
        return scores, frame_scores_list

    def _get_openvino_scores_single(self, model, specs):
        """Run full blocks and a short final batch, padding only fixed models."""
        import torch

        batch = model.input().partial_shape[0]
        block_size = (
            batch.get_length()
            if batch.is_static
            else self.cfg.infer.openvino_block_size
        )
        num_blocks = (specs.shape[0] + block_size - 1) // block_size

        # Platt scaling parameters
        w = self.cfg.infer.scaling_coefficient
        b = self.cfg.infer.scaling_intercept

        try:
            output_layer = model.output(0)
            has_frame_output = len(model.outputs) > 1
            if has_frame_output:
                frame_output_layer = model.output(1)
        except Exception as e:
            raise InferenceError(f"Failed to get model output layer: {str(e)}")

        model_scores = []
        model_frame_scores = []

        for i in range(num_blocks):
            start_idx = i * block_size
            end_idx = min((i + 1) * block_size, specs.shape[0])
            block = specs[start_idx:end_idx]

            if batch.is_static and block.shape[0] < block_size:
                pad_shape = (block_size - block.shape[0], *block.shape[1:])
                padding = np.zeros(pad_shape, dtype=block.dtype)
                block = np.concatenate((block, padding), axis=0)

            infer_result = model(block)
            result = infer_result[output_layer]
            result = torch.sigmoid(torch.tensor(result) * w + b).cpu().numpy()
            model_scores.append(result[: end_idx - start_idx])

            if has_frame_output:
                frame_result = infer_result[frame_output_layer]
                frame_result = (
                    torch.sigmoid(torch.tensor(frame_result) * w + b).cpu().numpy()
                )
                model_frame_scores.append(frame_result[: end_idx - start_idx])

        scores = np.concatenate(model_scores, axis=0)
        frame_scores = (
            np.concatenate(model_frame_scores, axis=0) if model_frame_scores else None
        )
        return scores, frame_scores

    def get_class_name(self, label: str) -> str:
        """Map a label (name, code, alt_name, or alt_code) back to the class name."""
        if self.cfg.infer.label_field == "names":
            return label
        elif self.cfg.infer.label_field == "codes":
            mapping = self.code_to_name
        elif self.cfg.infer.label_field == "alt_names":
            mapping = self.alt_name_to_name
        else:
            mapping = self.alt_code_to_name

        return mapping.get(label, label)
