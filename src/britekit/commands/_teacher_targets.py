#!/usr/bin/env python3

# File name starts with _ to keep it out of typeahead for API users.
# Defer heavyweight imports to improve --help performance.
import csv
from contextlib import ExitStack
import json
import hashlib
import logging
from copy import deepcopy
from numbers import Integral
from pathlib import Path
import pickle
import time
from typing import Optional

import click

from britekit.core.config_loader import get_config
from britekit.core import util


def _sha256(path: Path) -> str:
    digest = hashlib.sha256()
    with path.open("rb") as file:
        for block in iter(lambda: file.read(1024 * 1024), b""):
            digest.update(block)
    return digest.hexdigest()


def _source_fingerprint(path: Path) -> dict:
    if not path.is_dir():
        return {"path": str(path), "sha256": _sha256(path)}
    # Hash the complete store, using a deterministic aggregate independent of
    # absolute paths. Include names so swapped files cannot share a fingerprint.
    names = (
        "manifest.json",
        "specs.bin",
        "offsets.npy",
        "label_values.npy",
        "label_offsets.npy",
        "segment_ids.npy",
        "recording_ids.npy",
    )
    files = {name: _sha256(path / name) for name in sorted(names)}
    digest = hashlib.sha256(
        json.dumps(files, sort_keys=True, separators=(",", ":")).encode()
    ).hexdigest()
    return {
        "path": str(path),
        "sha256": digest,
        "hash_method": "sha256-file-map-v1",
        "files": files,
    }


def _validate_probabilities(values, name):
    import numpy as np

    if not np.isfinite(values).all() or (values < 0).any() or (values > 1).any():
        raise ValueError(f"{name} must be finite probabilities in [0, 1]")


def teacher_targets(
    train_pickle_path: str,
    checkpoint_path: str,
    output_path: str,
    cfg_path: Optional[str] = None,
    batch_size: int = 256,
    device: Optional[str] = None,
    classes_path: Optional[str] = None,
    code_mapping: Optional[dict[str, str]] = None,
    hard: Optional[float] = None,
    clip: float = 0.0,
) -> None:
    """
    Generate segment and frame targets from a checkpoint or ensemble.

    The input is an indexed training store or a legacy training pickle with stable segment IDs.
    Stored spectrograms must match the teachers' source representation. Linear
    features are converted to dB per teacher when its checkpoint requests it,
    using its power, top_db, and db_power settings, without training augmentation.
    Each checkpoint must cover the store classes. Outputs are selected in store order.
    For an ensemble directory, probabilities are averaged across all checkpoints.
    Targets are written batch by batch into a new indexed store directory.
    Segment arrays use float32; optional SED frame arrays use float16.
    The output directory must not already exist. Calibration and application-level
    filtering are not applied. The manifest reports peak exported scores on labeled
    positives when training labels are supplied.

    Args:
    - train_pickle_path (str): Path to an indexed training store or legacy training pickle.
    - checkpoint_path (str): Path to a teacher checkpoint or ensemble directory.
    - output_path (str): New output directory for the indexed teacher-target store.
    - cfg_path (str, optional): Path to YAML configuration overrides.
    - batch_size (int): Number of spectrograms per inference batch.
    - device (str, optional): Inference device, such as cpu, cuda, or mps.
    - classes_path (str, optional): CSV with a Code column matching the training
      pickle's class set. Select and reorder each teacher's outputs to the
      training pickle's class order. Teachers may contain additional classes.
    - hard (float, optional): Threshold ensemble probabilities at this value in [0, 1].
      Omit to retain soft probabilities.
    - clip (float): Zero final segment and frame scores at or below this value.
    - code_mapping (dict, optional): Map checkpoint codes to training codes,
      for example {"BADO": "BAOW"}. Output codes retain the training names.
    """
    from britekit.core.convert_pickles import _destination

    # Close mapped outputs before publishing or removing the temporary directory.
    with _destination(Path(output_path)) as directory, ExitStack() as resources:
        _generate_targets(
            train_pickle_path,
            checkpoint_path,
            output_path,
            cfg_path,
            batch_size,
            device,
            classes_path=classes_path,
            code_mapping=code_mapping,
            hard=hard,
            clip=clip,
            store_directory=directory,
            resources=resources,
        )


def _generate_targets(
    train_pickle_path: str,
    checkpoint_path: str,
    output_path: str,
    cfg_path: Optional[str],
    batch_size: int,
    device: Optional[str],
    *,
    classes_path: Optional[str] = None,
    code_mapping: Optional[dict[str, str]] = None,
    hard: Optional[float] = None,
    clip: float = 0.0,
    frame_labels_only: bool = False,
    full_segment_classes: Optional[list[str]] = None,
    store_directory: Optional[Path] = None,
    resources: Optional[ExitStack] = None,
) -> None:
    """Shared inference for distillation targets and legacy frame-label pickles."""
    import numpy as np

    from britekit.core.audio_util import convert_to_db
    from britekit.core.convert_pickles import _manifest, _save
    from britekit.core.teacher_target_stats import TeacherTargetStats
    from britekit.core.indexed_store import read_store
    from britekit.models import model_loader

    if hard is not None and not 0 <= hard <= 1:
        raise ValueError("hard threshold must be between 0 and 1")
    if not 0 <= clip <= 1:
        raise ValueError("clip must be between 0 and 1")
    if batch_size < 1:
        raise ValueError("batch_size must be at least 1")
    if full_segment_classes is not None:
        if isinstance(full_segment_classes, str) or any(
            not isinstance(name, str) or not name.strip()
            for name in full_segment_classes
        ):
            raise ValueError(
                "full_segment_classes must be a list of nonempty class names"
            )
        if full_segment_classes and not frame_labels_only:
            raise ValueError("full_segment_classes requires frame-label generation")

    code_mapping = code_mapping or {}
    if any(
        not isinstance(old, str)
        or not old.strip()
        or not isinstance(new, str)
        or not new.strip()
        for old, new in code_mapping.items()
    ):
        raise ValueError("Code mappings must contain nonempty string codes")

    source_path = Path(train_pickle_path)
    teacher_path = Path(checkpoint_path)
    destination = Path(output_path)

    logging.info("Loading training spectrograms from %s", source_path)
    if source_path.is_dir():
        training_data = read_store(str(source_path), "training")
    else:
        with source_path.open("rb") as source_file:
            training_data = pickle.load(source_file)

    required_keys: tuple[str, ...] = ("class_codes", "spec_values", "spec_segment_ids")
    if frame_labels_only:
        required_keys += ("spec_class_indexes",)
    if full_segment_classes:
        required_keys += ("class_names",)
    missing = [key for key in required_keys if key not in training_data]
    if missing:
        raise ValueError(f"Training pickle is missing required keys: {missing}")

    class_codes = list(training_data["class_codes"])
    if classes_path is not None:
        with open(classes_path, encoding="utf-8-sig", newline="") as file:
            reader = csv.DictReader(file)
            if "Code" not in (reader.fieldnames or []):
                raise ValueError("Classes CSV must contain a Code column")
            requested_codes = [row["Code"].strip() for row in reader]
        if not requested_codes or any(not code for code in requested_codes):
            raise ValueError("Classes CSV must contain nonempty class codes")
        if len(requested_codes) != len(set(requested_codes)):
            raise ValueError("Classes CSV contains duplicate class codes")
        if len(class_codes) != len(set(class_codes)) or set(requested_codes) != set(
            class_codes
        ):
            raise ValueError(
                "Classes CSV class codes must match the training pickle's class set"
            )
    specs = training_data["spec_values"]
    segment_ids = list(training_data["spec_segment_ids"])
    if len(specs) != len(segment_ids):
        raise ValueError(
            "Training pickle has different numbers of spectrograms and segment IDs"
        )
    if len(segment_ids) != len(set(segment_ids)):
        raise ValueError("Training pickle contains duplicate segment IDs")

    if not specs:
        raise ValueError("Training pickle contains no spectrograms")
    if not class_codes or len(class_codes) != len(set(class_codes)):
        raise ValueError("Training data must have unique, nonempty class codes")
    if any(
        not isinstance(sid, Integral) or isinstance(sid, bool) for sid in segment_ids
    ):
        raise ValueError("Training data requires integer segment IDs")

    label_indexes = []
    if frame_labels_only:
        if not specs:
            raise ValueError("Training pickle contains no spectrograms")
        if not class_codes or len(class_codes) != len(set(class_codes)):
            raise ValueError("Training pickle must have unique, nonempty class codes")
        labels = training_data["spec_class_indexes"]
        if len(labels) != len(specs):
            raise ValueError(
                "Training pickle has different numbers of labels and spectrograms"
            )
        for segment_id, indexes in zip(segment_ids, labels):
            if not isinstance(segment_id, Integral) or isinstance(segment_id, bool):
                raise ValueError("Frame-label pickle requires integer segment IDs")
            if len(indexes) != 1:
                raise ValueError(
                    f"Segment {segment_id} must have exactly one class label; "
                    "the pickle-frame format stores one curve per segment"
                )
            index = indexes[0]
            if (
                not isinstance(index, Integral)
                or isinstance(index, bool)
                or not 0 <= int(index) < len(class_codes)
            ):
                raise ValueError(
                    f"Invalid class index for segment {segment_id}: {index}"
                )
            label_indexes.append(int(index))

    full_segment_indexes: set[int] = set()
    if full_segment_classes:
        class_names = list(training_data["class_names"])
        if (
            len(class_names) != len(class_codes)
            or any(
                not isinstance(name, str) or not name.strip() for name in class_names
            )
            or len(class_names) != len(set(class_names))
        ):
            raise ValueError(
                "Training pickle must have unique, nonempty class_names matching class_codes"
            )
        unknown_names = sorted(set(full_segment_classes) - set(class_names))
        if unknown_names:
            raise ValueError(f"Unknown full-segment class names: {unknown_names}")
        full_segment_indexes = {
            class_names.index(name) for name in full_segment_classes
        }
        logging.info(
            "Forcing all-one frame labels for %d segments in classes: %s",
            sum(index in full_segment_indexes for index in label_indexes),
            ", ".join(sorted(set(full_segment_classes))),
        )

    cfg = deepcopy(get_config(cfg_path))
    # Distillation targets are the teachers' uncalibrated sigmoid probabilities.
    cfg.infer.scaling_coefficient = 1.0
    cfg.infer.scaling_intercept = 0.0
    inference_device = device or util.get_device()
    checkpoint_files = (
        [teacher_path]
        if teacher_path.is_file()
        else sorted(teacher_path.glob("*.ckpt"))
    )
    if not checkpoint_files:
        raise ValueError(f"No checkpoint files found in {teacher_path}")
    if destination.resolve() in {
        source_path.resolve(),
        *(p.resolve() for p in checkpoint_files),
    }:
        raise ValueError(
            "Output path must differ from the training pickle and checkpoints"
        )

    logging.info(
        "Generating targets for %d spectrograms and %d classes using %d teacher checkpoint(s) on %s",
        len(specs),
        len(class_codes),
        len(checkpoint_files),
        inference_device,
    )
    models = []
    model_class_indexes = []
    for model_index, checkpoint_file in enumerate(checkpoint_files, start=1):
        logging.info(
            "Loading teacher %d/%d: %s",
            model_index,
            len(checkpoint_files),
            checkpoint_file.name,
        )
        model = model_loader.load_from_checkpoint(
            str(checkpoint_file), apply_training_config=False
        ).eval()
        # Keep each teacher's preprocessing independent of other checkpoints
        # and of the caller's global config.
        model.apply_training_config(deepcopy(cfg))
        model = model.to(inference_device)
        model_codes = [code_mapping.get(code, code) for code in model.train_class_codes]
        if frame_labels_only:
            missing_codes = sorted(set(class_codes) - set(model_codes))
            if len(model_codes) != len(set(model_codes)) or missing_codes:
                raise ValueError(
                    f"Checkpoint {checkpoint_file.name} must have unique class codes "
                    f"covering the training classes; missing: {missing_codes}"
                )
            model_class_indexes.append(
                np.asarray([model_codes.index(class_codes[i]) for i in label_indexes])
            )
        else:
            missing_codes = sorted(set(class_codes) - set(model_codes))
            if len(model_codes) != len(set(model_codes)) or missing_codes:
                raise ValueError(
                    f"Checkpoint {checkpoint_file.name} must have unique class codes "
                    f"covering the training classes; missing: {missing_codes}"
                )
            model_class_indexes.append(
                np.asarray([model_codes.index(code) for code in class_codes])
            )
        models.append(model)

    audio = models[0].cfg.audio
    height = audio.spec_height
    width = audio.spec_width
    source_keys = ["spec_height", "spec_width", "power", "decibels"]
    if frame_labels_only:
        source_keys += [
            "spec_duration",
            "sampling_rate",
            "win_length",
            "n_fft",
            "min_freq",
            "max_freq",
            "freq_scale",
            "mel_norm",
            "log_freq_gain",
        ]
        if audio.decibels:
            source_keys += ["top_db", "db_power"]
    for model in models:
        settings = model.cfg.audio
        for key in source_keys:
            if getattr(settings, key) != getattr(audio, key):
                raise ValueError(f"Teacher ensemble source features differ: {key}")
        if settings.convert_to_db and settings.decibels:
            raise ValueError(
                "convert_to_db requires a linear pickle and audio.decibels=false"
            )
        if frame_labels_only and model.cfg.train.sed_fps != models[0].cfg.train.sed_fps:
            raise ValueError(
                "Frame-label ensemble checkpoints must have matching sed_fps"
            )

    def mapped_output(name, shape, dtype):
        if store_directory is None or resources is None:
            raise ValueError("Teacher targets require an output store")
        array = np.lib.format.open_memmap(
            store_directory / f"{name}.npy", mode="w+", dtype=dtype, shape=shape
        )
        resources.callback(array._mmap.close)
        resources.callback(array.flush)
        return array

    probabilities = (
        None
        if frame_labels_only
        else mapped_output("probabilities", (len(specs), len(class_codes)), np.float32)
    )
    stats = TeacherTargetStats(
        class_codes,
        None if frame_labels_only else training_data.get("spec_class_indexes"),
        len(specs),
    )
    frame_probabilities = None
    expected_has_frames = None
    frame_labels = {}
    num_batches = (len(specs) + batch_size - 1) // batch_size
    progress_interval = max(1, num_batches // 100)
    inference_start = time.monotonic()
    for start in range(0, len(specs), batch_size):
        end = min(start + batch_size, len(specs))
        batch = np.empty((end - start, 1, height, width), dtype=np.float32)
        for index, compressed_spec in enumerate(specs[start:end]):
            expanded = util.expand_spectrogram(compressed_spec, cfg=models[0].cfg)
            batch[index] = expanded.reshape(1, height, width)
        predictions = []
        for model_index, model in enumerate(models):
            settings = model.cfg.audio
            model_batch = batch
            if settings.convert_to_db:
                model_batch = convert_to_db(
                    batch,
                    settings.power,
                    settings.top_db,
                    db_power=settings.db_power,
                )
            segment_scores, frames = model.predict(model_batch, inference_device)
            if frame_labels_only:
                if frames is None:
                    raise ValueError(
                        "Frame-label generation requires SED frame outputs from every checkpoint"
                    )
                frames = np.asarray(frames)
                expected = (
                    end - start,
                    len(model.train_class_codes),
                    round(settings.spec_duration * model.cfg.train.sed_fps),
                )
                if frames.shape != expected:
                    raise ValueError(
                        f"Unexpected frame output shape: {frames.shape}; expected {expected}"
                    )
                # Select the known class, retaining only one curve per source
                # segment instead of allocating all classes for the full dataset.
                frames = frames[
                    np.arange(end - start), model_class_indexes[model_index][start:end]
                ][:, None, :]
                if (
                    not np.isfinite(frames).all()
                    or (frames < 0).any()
                    or (frames > 1).any()
                ):
                    raise ValueError(
                        "Frame outputs must be finite probabilities in [0, 1]"
                    )
            else:
                expected_shape = (end - start, len(model.train_class_codes))
                if np.shape(segment_scores) != expected_shape:
                    raise ValueError(
                        f"Unexpected teacher segment output shape: {np.shape(segment_scores)}"
                    )
                if frames is not None and (
                    np.ndim(frames) != 3 or np.shape(frames)[:2] != expected_shape
                ):
                    raise ValueError(
                        f"Unexpected teacher frame output shape: {np.shape(frames)}"
                    )
                indexes = model_class_indexes[model_index]
                segment_scores = np.asarray(segment_scores)[:, indexes]
                if frames is not None:
                    frames = np.asarray(frames)[:, indexes, :]
            if not frame_labels_only:
                segment_scores = np.asarray(segment_scores)
                if segment_scores.shape != (end - start, len(class_codes)):
                    raise ValueError(
                        f"Unexpected teacher segment output shape: {segment_scores.shape}"
                    )
                _validate_probabilities(segment_scores, "Segment outputs")
                if frames is not None:
                    frames = np.asarray(frames)
                    if frames.ndim != 3:
                        raise ValueError(
                            f"Unexpected teacher frame output shape: {frames.shape}"
                        )
                    _validate_probabilities(frames, "Frame outputs")
            predictions.append((segment_scores, frames))
        if probabilities is not None:
            scores = [prediction[0] for prediction in predictions]
            averaged_scores = np.mean(scores, axis=0, dtype=np.float32)
            probabilities[start:end] = (
                (averaged_scores >= hard) if hard is not None else averaged_scores
            )

        frame_scores = [prediction[1] for prediction in predictions]
        has_frame_scores = [frame_output is not None for frame_output in frame_scores]
        if any(has_frame_scores) and not all(has_frame_scores):
            raise ValueError(
                "Teacher ensemble mixes models with and without frame outputs"
            )
        if expected_has_frames is None:
            expected_has_frames = all(has_frame_scores)
        elif expected_has_frames != all(has_frame_scores):
            raise ValueError(
                "Teacher frame output availability changed between batches"
            )
        if all(has_frame_scores):
            valid_frame_scores = [
                frame_output
                for frame_output in frame_scores
                if frame_output is not None
            ]
            first_shape = valid_frame_scores[0].shape
            if any(
                frame_output.shape != first_shape
                for frame_output in valid_frame_scores[1:]
            ):
                raise ValueError(
                    "Teacher ensemble checkpoints have different frame output shapes"
                )
            if first_shape[-1] < 1:
                raise ValueError("Teacher frame outputs must have at least one frame")
            if first_shape[:2] != (
                end - start,
                1 if frame_labels_only else len(class_codes),
            ):
                raise ValueError(
                    f"Unexpected teacher frame output shape: {first_shape}"
                )
            averaged_frames = np.asarray(
                np.mean(valid_frame_scores, axis=0, dtype=np.float32), dtype=np.float32
            )
            if frame_labels_only:
                for segment_id, class_index, curve in zip(
                    segment_ids[start:end],
                    label_indexes[start:end],
                    averaged_frames[:, 0],
                ):
                    frame_labels[int(segment_id)] = (
                        np.ones_like(curve)
                        if class_index in full_segment_indexes
                        else curve.copy()
                    )
            elif frame_probabilities is None:
                frame_probabilities = mapped_output(
                    "frame_probabilities",
                    (len(specs), len(class_codes), first_shape[2]),
                    np.float16,
                )
                logging.info(
                    "Teacher frame targets have %d frames per spectrogram",
                    first_shape[2],
                )
            elif frame_probabilities.shape[2] != first_shape[2]:
                raise ValueError("Teacher frame output length changed between batches")
            if frame_probabilities is not None:
                frame_probabilities[start:end] = (
                    (averaged_frames >= hard) if hard is not None else averaged_frames
                )
        elif frame_probabilities is not None:
            raise ValueError("Teacher frame outputs disappeared between batches")
        if probabilities is not None:
            if clip:
                for targets in (probabilities, frame_probabilities):
                    if targets is not None:
                        batch = targets[start:end]
                        batch[batch <= clip] = 0
            stats.update(
                range(start, end),
                probabilities[start:end],
                None if frame_probabilities is None else frame_probabilities[start:end],
            )
        batch_number = start // batch_size + 1
        if (
            batch_number == 1
            or batch_number % progress_interval == 0
            or end == len(specs)
        ):
            elapsed = time.monotonic() - inference_start
            rate = end / elapsed if elapsed > 0 else 0.0
            logging.info(
                "Teacher inference: %d/%d spectrograms (%.1f%%), %.1f spectrograms/s",
                end,
                len(specs),
                100 * end / len(specs) if specs else 100.0,
                rate,
            )

    if frame_labels_only:
        _write_targets(destination, frame_labels)
        logging.info(
            "Wrote soft frame labels for %d segments (%d frames, %s fps, %s seconds) to %s",
            len(frame_labels),
            len(next(iter(frame_labels.values()))),
            models[0].cfg.train.sed_fps,
            audio.spec_duration,
            destination,
        )
        return

    logging.info("Computing source and checkpoint fingerprints")
    output = {
        "format_version": 2,
        "class_codes": class_codes,
        "source": _source_fingerprint(source_path),
        "teacher": {
            "path": str(teacher_path),
            "ensemble_method": "mean_probability",
            "positive_target_stats": stats.summary(),
            "code_mapping": code_mapping,
            "hard_labels": hard is not None,
            "hard_threshold": hard,
            "clip_threshold": clip,
            "checkpoints": [
                {
                    "name": path.name,
                    "sha256": _sha256(path),
                }
                for path in checkpoint_files
            ],
        },
    }
    assert store_directory is not None
    _save(store_directory, "segment_ids", np.asarray(segment_ids))
    _manifest(store_directory, "teacher-targets", source_path, len(specs), output)
    assert probabilities is not None
    logging.info(
        "Wrote teacher targets with segment shape %s and frame shape %s to %s",
        probabilities.shape,
        None if frame_probabilities is None else frame_probabilities.shape,
        destination,
    )


def _write_targets(destination: Path, output) -> None:
    destination.parent.mkdir(parents=True, exist_ok=True)
    temporary = destination.with_name(f".{destination.name}.tmp")
    try:
        with temporary.open("wb") as file:
            pickle.dump(output, file, protocol=pickle.HIGHEST_PROTOCOL)
        temporary.replace(destination)
    finally:
        if temporary.exists():
            temporary.unlink()


@click.command(
    name="teacher-targets",
    short_help="Generate soft or hard training targets from a model ensemble.",
    help=util.cli_help_from_doc(teacher_targets.__doc__),
)
@click.argument("train_pickle_path", type=click.Path(exists=True))
@click.option(
    "--checkpoints",
    "checkpoint_path",
    type=click.Path(exists=True),
    required=True,
    help="Teacher checkpoint or directory containing an ensemble.",
)
@click.option(
    "-o",
    "--output",
    "output_path",
    type=click.Path(file_okay=False),
    required=True,
    help="New indexed teacher-target store directory (must not exist).",
)
@click.option(
    "-c",
    "--cfg",
    "cfg_path",
    type=click.Path(exists=True, dir_okay=False),
    help="Path to YAML configuration overrides.",
)
@click.option(
    "--batch-size", type=click.IntRange(min=1), default=256, show_default=True
)
@click.option("--device", type=click.Choice(["cpu", "cuda", "mps"]))
@click.option(
    "--classes",
    "classes_path",
    type=click.Path(exists=True, dir_okay=False),
    help="Class CSV with a Code column matching the training pickle's class set.",
)
@click.option(
    "--map-code",
    "code_pairs",
    multiple=True,
    metavar="OLD=NEW",
    help="Map a checkpoint code to a training code, e.g. BADO=BAOW. Repeat as needed.",
)
@click.option(
    "--clip",
    type=click.FloatRange(0, 1),
    default=0.0,
    show_default=True,
    help="Zero final segment and frame scores at or below this value after any --hard conversion. Use 0 to disable.",
)
@click.option(
    "--hard",
    type=click.FloatRange(0, 1),
    default=None,
    help="Threshold averaged clip and frame probabilities at this value (default: soft).",
)
def _teacher_targets_cmd(
    train_pickle_path: str,
    checkpoint_path: str,
    output_path: str,
    cfg_path: Optional[str],
    batch_size: int,
    device: Optional[str],
    classes_path: Optional[str] = None,
    code_pairs: tuple[str, ...] = (),
    hard: Optional[float] = None,
    clip: float = 0.0,
) -> None:
    code_mapping = {}
    for pair in code_pairs:
        old, separator, new = pair.partition("=")
        old, new = old.strip(), new.strip()
        if not separator or not old or not new or "=" in new:
            raise click.BadParameter("Expected OLD=NEW", param_hint="--map-code")
        if old in code_mapping:
            raise click.BadParameter(
                f"Duplicate mapping for {old}", param_hint="--map-code"
            )
        code_mapping[old] = new
    util.set_logging()
    teacher_targets(
        train_pickle_path,
        checkpoint_path,
        output_path,
        cfg_path,
        batch_size,
        device,
        classes_path=classes_path,
        code_mapping=code_mapping,
        hard=hard,
        clip=clip,
    )
