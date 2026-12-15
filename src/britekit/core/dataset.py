#!/usr/bin/env python3

import copy
import math
import random
from typing import Any, Callable, List, Optional, Sequence, Mapping, cast

import numpy as np
import torch
from omegaconf import OmegaConf
from torch.utils.data import Dataset

from britekit.core.augmentation import AugmentationPipeline, apply_fade, fade_after_db
from britekit.core.config_loader import BaseConfig, get_config
from britekit.core.util import expand_spectrogram


class SpectrogramDataset(Dataset):
    """
    Training dataset created from pickled data.

    Attributes:
        compressed_specs: List of compressed spectrograms.
        class_indexes: Element i has list of class indexes for spectrogram i,
                since a spectrogram may have more than one class.
        num_classes: Number of classes.
        noise_class_index: Index of the noise class, or -1 if not defined.
        is_training: True if training, else false.
    """

    def __init__(
        self,
        compressed_specs: Sequence[Any],
        class_indexes: Sequence[List[int]],
        num_classes: int,
        noise_class_index: int = -1,
        is_training: bool = True,
        segment_ids: Optional[Sequence[int]] = None,
        recording_ids: Optional[Sequence[int]] = None,
        frame_label_dict: Optional[Mapping[int, np.ndarray]] = None,
        teacher_targets: Any = None,
        teacher_frame_targets: Any = None,
        teacher_target_mask: Optional[np.ndarray] = None,
    ):
        # Input validation
        if not compressed_specs or not class_indexes:
            raise ValueError("compressed_specs and class_indexes cannot be empty")

        if len(compressed_specs) != len(class_indexes):
            raise ValueError(
                f"Mismatch between compressed_specs ({len(compressed_specs)}) and class_indexes ({len(class_indexes)}) lengths"
            )

        if num_classes <= 0:
            raise ValueError(f"num_classes must be positive, got {num_classes}")

        # Validate class indexes are within bounds
        for i, indexes in enumerate(class_indexes):
            if not indexes:  # Empty list is valid (no classes)
                continue
            for class_idx in indexes:
                if class_idx < 0 or class_idx >= num_classes:
                    raise ValueError(
                        f"Class index {class_idx} at position {i} is out of bounds [0, {num_classes})"
                    )

        self.compressed_specs = compressed_specs
        self.class_indexes = class_indexes
        self.num_classes = num_classes
        self.noise_class_index = noise_class_index
        self.is_training = is_training
        self.segment_ids = segment_ids
        self.recording_ids = recording_ids
        self.frame_label_dict = frame_label_dict
        if teacher_targets is not None and teacher_targets.shape != (
            len(compressed_specs),
            num_classes,
        ):
            raise ValueError(
                "teacher_targets must have shape "
                f"({len(compressed_specs)}, {num_classes}), got {teacher_targets.shape}"
            )
        mask = getattr(teacher_targets, "class_mask", None)
        self.teacher_class_mask = (
            torch.from_numpy(mask) if mask is not None and not mask.all() else None
        )
        self.teacher_targets = teacher_targets
        if teacher_target_mask is not None:
            if teacher_targets is None or teacher_target_mask.shape != (
                len(compressed_specs),
            ):
                raise ValueError(
                    "teacher_target_mask requires one entry per teacher target"
                )
        self.teacher_target_mask = (
            np.asarray(teacher_target_mask, dtype=bool)
            if teacher_target_mask is not None
            else np.full(len(compressed_specs), teacher_targets is not None, dtype=bool)
        )

        # Resolve preprocessing settings once and pass them with the dataset to
        # workers, including those that start with a fresh process-global config.
        cfg = get_config()
        self.cfg = (
            cast(BaseConfig, OmegaConf.to_object(cfg))
            if OmegaConf.is_config(cfg)
            else copy.deepcopy(cfg)
        )
        if self.cfg.audio.convert_to_db and self.cfg.audio.decibels:
            raise ValueError(
                "convert_to_db requires a linear pickle and audio.decibels=false"
            )
        levels = self.cfg.train.simple_merge_db
        if levels is not None:
            if self.cfg.audio.decibels or self.cfg.audio.power not in (1, 2):
                raise ValueError(
                    "simple_merge_db requires linear spectrograms with audio.power=1 or 2"
                )
            if not self.cfg.audio.convert_to_db and self.cfg.audio.db_power != 1:
                raise ValueError("simple_merge_db requires db_power=1")
            try:
                valid = (
                    not isinstance(levels, (str, bytes))
                    and len(levels) > 0
                    and all(np.isfinite(float(v)) and float(v) >= 0 for v in levels)
                )
            except (TypeError, ValueError):
                valid = False
            if not valid:
                raise ValueError(
                    "simple_merge_db must be a nonempty list of finite nonnegative dB attenuations"
                )
        num_frames = round(self.cfg.audio.spec_duration * self.cfg.train.sed_fps)
        if teacher_frame_targets is not None and teacher_frame_targets.shape != (
            len(compressed_specs),
            num_classes,
            num_frames,
        ):
            raise ValueError(
                "teacher_frame_targets must have shape "
                f"({len(compressed_specs)}, {num_classes}, {num_frames}), got "
                f"{teacher_frame_targets.shape}"
            )
        self.teacher_frame_targets = teacher_frame_targets

        # get indexes of all specs that contain only noise
        self.noise_indexes = []
        for i, item in enumerate(class_indexes):
            if len(item) == 1 and item[0] == noise_class_index:
                self.noise_indexes.append(i)

        self.augment: Optional[Callable] = None
        if is_training and self.cfg.train.augment:
            self.augment = AugmentationPipeline(self.cfg, self)

    def __len__(self):
        return len(self.compressed_specs)

    def __getitem__(self, idx):
        # Validate index bounds
        if idx < 0 or idx >= len(self.compressed_specs):
            raise IndexError(
                f"Index {idx} out of bounds [0, {len(self.compressed_specs)})"
            )

        spec = self._get_spec(idx)

        label_indexes = self.class_indexes[idx]
        label_tensor = torch.zeros(self.num_classes, dtype=torch.float)
        label_tensor[label_indexes] = 1.0
        teacher_tensor = (
            torch.from_numpy(self.teacher_targets[idx].copy())
            if self.teacher_targets is not None
            else None
        )
        teacher_frame_tensor = (
            torch.from_numpy(self.teacher_frame_targets[idx].astype(np.float32)).T
            if self.teacher_frame_targets is not None
            else None
        )
        has_frame_label = self._has_frame_label(idx)
        has_teacher_target = bool(self.teacher_target_mask[idx])

        merged_frames = None
        mixup = False
        cutmix_info = (
            None  # (time_range, other_label, original_label) if cutmix was applied
        )
        if self.is_training and self.augment:
            if (
                self.cfg.train.multi_label
                and self.class_indexes[idx][0] != self.noise_class_index
            ):
                r = random.random()
                if r < self.cfg.train.prob_simple_merge:
                    if self.cfg.train.simple_merge_db is not None:
                        spec, label_tensor, other_index, merged_frames = (
                            self._merge_specs_db(idx, spec, label_tensor)
                        )
                    else:
                        spec, label_tensor, other_index = self._merge_specs(
                            spec, label_tensor, self.class_indexes[idx]
                        )
                    if teacher_tensor is not None and other_index is not None:
                        other = torch.from_numpy(self.teacher_targets[other_index])
                        teacher_tensor = 1 - (1 - teacher_tensor) * (1 - other)
                    if teacher_frame_tensor is not None and other_index is not None:
                        other_frames = torch.from_numpy(
                            self.teacher_frame_targets[other_index].astype(np.float32)
                        ).T
                        teacher_frame_tensor = 1 - (1 - teacher_frame_tensor) * (
                            1 - other_frames
                        )
                    if other_index is not None:
                        has_frame_label = has_frame_label and self._has_frame_label(
                            other_index
                        )
                        has_teacher_target = has_teacher_target and bool(
                            self.teacher_target_mask[other_index]
                        )
                        mixup = True
                elif r < self.cfg.train.prob_simple_merge + self.cfg.train.prob_mixup:
                    spec, label_tensor, other_index, lam = self._mixup(
                        spec, label_tensor, self.class_indexes[idx]
                    )
                    if teacher_tensor is not None:
                        other = torch.from_numpy(self.teacher_targets[other_index])
                        teacher_tensor = lam * teacher_tensor + (1 - lam) * other
                    if teacher_frame_tensor is not None:
                        other_frames = torch.from_numpy(
                            self.teacher_frame_targets[other_index].astype(np.float32)
                        ).T
                        teacher_frame_tensor = (
                            lam * teacher_frame_tensor + (1 - lam) * other_frames
                        )
                    has_frame_label = has_frame_label and self._has_frame_label(
                        other_index
                    )
                    has_teacher_target = has_teacher_target and bool(
                        self.teacher_target_mask[other_index]
                    )
                    mixup = True
                elif (
                    r
                    < self.cfg.train.prob_simple_merge
                    + self.cfg.train.prob_mixup
                    + self.cfg.train.prob_cutmix
                ):
                    original_label = label_tensor.clone()
                    spec, label_tensor, time_range, other_label, other_index, lam = (
                        self._cutmix(spec, label_tensor, self.class_indexes[idx])
                    )
                    if teacher_tensor is not None:
                        other = torch.from_numpy(self.teacher_targets[other_index])
                        teacher_tensor = lam * teacher_tensor + (1 - lam) * other
                    if teacher_frame_tensor is not None:
                        other_frames = torch.from_numpy(
                            self.teacher_frame_targets[other_index].astype(np.float32)
                        ).T
                        teacher_frame_tensor = (
                            lam * teacher_frame_tensor + (1 - lam) * other_frames
                        )
                    has_frame_label = has_frame_label and self._has_frame_label(
                        other_index
                    )
                    has_teacher_target = has_teacher_target and bool(
                        self.teacher_target_mask[other_index]
                    )
                    cutmix_info = (time_range, other_label, original_label)
                    mixup = True

            frame_labels = (
                merged_frames
                if merged_frames is not None
                else self._get_frame_labels(idx, label_tensor, mixup, cutmix_info)
            )
            if teacher_frame_tensor is None:
                spec, frame_labels = self.augment(spec, frame_labels=frame_labels)
            else:
                combined_frames = torch.cat((frame_labels, teacher_frame_tensor), dim=1)
                spec, combined_frames = self.augment(spec, frame_labels=combined_frames)
                frame_labels = combined_frames[:, : self.num_classes]
                teacher_frame_tensor = combined_frames[:, self.num_classes :]
        else:
            frame_labels = self._get_frame_labels(idx, label_tensor, mixup, cutmix_info)

        if self.cfg.audio.convert_to_db:
            from britekit.core.audio_util import convert_to_db

            spec = convert_to_db(
                spec,
                self.cfg.audio.power,
                self.cfg.audio.top_db,
                db_power=self.cfg.audio.db_power,
            )

        if self.is_training and self.augment and fade_after_db(self.cfg):
            spec = apply_fade(spec, self.cfg)

        # expand_spectrogram and the augmentation pipeline produce float32
        # arrays, so avoid another full spectrogram copy here.
        spec_tensor = torch.from_numpy(np.ascontiguousarray(spec, dtype=np.float32))
        mixup = torch.tensor(mixup)

        item = {
            "input": spec_tensor,
            "segment_labels": label_tensor,
            "mixup": mixup,
            "frame_labels": frame_labels,
        }
        if self.cfg.train.teacher_only_if_no_frame:
            supervision_mask = float(has_frame_label or not has_teacher_target)
            item["hard_segment_mask"] = torch.tensor(supervision_mask)
            item["frame_label_mask"] = torch.tensor(supervision_mask)
        if self.teacher_class_mask is not None:
            item["teacher_class_mask"] = self.teacher_class_mask
            # Stored curves annotate one focal class. Synthetic/broadcast frame
            # labels are not temporal annotations for clip-only classes.
            annotated = torch.zeros(self.num_classes, dtype=torch.bool)
            sources = [idx] if not mixup else []
            if mixup and merged_frames is not None:
                sources = [idx, other_index]
            for source in sources:
                labels = self.class_indexes[source]
                if len(labels) == 1 and self._has_frame_label(source):
                    annotated[labels[0]] = True
            item["annotated_frame_classes"] = annotated
        if teacher_tensor is not None:
            item["teacher_segment_labels"] = teacher_tensor
            item["teacher_target_mask"] = torch.tensor(float(has_teacher_target))
        if teacher_frame_tensor is not None:
            item["teacher_frame_labels"] = teacher_frame_tensor
        return item

    def get_random_noise(self):
        """
        Return a random noise spec from the training data
        """
        if not self.noise_indexes:
            return None

        idx = random.randint(0, len(self.noise_indexes) - 1)
        return self._get_spec(self.noise_indexes[idx])

    # =============================================================================
    # Private Helper Methods
    # =============================================================================

    def _has_frame_label(self, idx):
        return (
            self.frame_label_dict is not None
            and self.segment_ids is not None
            and self.segment_ids[idx] in self.frame_label_dict
        )

    def _get_frame_labels(self, idx, label_tensor, mixup, cutmix_info=None):
        """
        Return frame-level labels as a (num_frames, num_classes) float32 tensor,
        where num_frames = round(spec_duration * sed_fps).

        For CutMix, assigns labelA to frames outside the pasted region and labelB
        to frames inside it, giving accurate per-frame supervision.

        If stored frame labels are available for this segment and no mixup occurred,
        use them for the present class. Otherwise fall back to broadcasting
        the segment label to all frames (all-ones behaviour).
        """
        num_frames = round(self.cfg.audio.spec_duration * self.cfg.train.sed_fps)

        if cutmix_info is not None:
            time_range, other_label, original_label = cutmix_info
            y1, y2 = time_range
            frame_start = max(0, round(y1 * num_frames / self.cfg.audio.spec_width))
            frame_end = min(
                num_frames, round(y2 * num_frames / self.cfg.audio.spec_width)
            )
            frame_labels = original_label.unsqueeze(0).expand(num_frames, -1).clone()
            if frame_end > frame_start:
                frame_labels[frame_start:frame_end] = other_label
            return frame_labels

        stored = None
        if (
            not mixup
            and self.frame_label_dict is not None
            and self.segment_ids is not None
        ):
            seg_id = self.segment_ids[idx]
            stored = self.frame_label_dict.get(seg_id)  # (num_frames,) or None

        present = (label_tensor > 0).nonzero(as_tuple=True)[0]
        if stored is not None and len(present) == 1:
            # Single-class segment: apply stored frame pattern to the present class.
            frame_labels = torch.zeros(
                num_frames, self.num_classes, dtype=torch.float32
            )
            stored_tensor = torch.from_numpy(stored.copy())
            frame_labels[:, present[0]] = stored_tensor
        else:
            # Multi-class or no stored labels: broadcast segment labels to all frames.
            frame_labels = label_tensor.unsqueeze(0).expand(num_frames, -1).clone()

        return frame_labels

    def _get_spec(self, idx):
        # Validate index bounds
        if idx < 0 or idx >= len(self.compressed_specs):
            raise IndexError(
                f"Index {idx} out of bounds [0, {len(self.compressed_specs)})"
            )

        return expand_spectrogram(self.compressed_specs[idx], cfg=self.cfg)

    def _mixup(self, spec, label_tensor, class_indexes):
        """
        Traditional mixup: blend two spectrograms and their labels with a lambda
        drawn from Beta(alpha, alpha). Unlike simple merge, this produces a
        weighted combination rather than a sum, so soft labels are used.
        """
        class_index_set = set(class_indexes)
        while True:
            other_index = random.randint(0, len(self.class_indexes) - 1)
            other_indexes = self.class_indexes[other_index]
            if (
                not any(i in class_index_set for i in other_indexes)
                and self.noise_class_index not in other_indexes
            ):
                break

        lam = np.random.beta(self.cfg.train.mixup_alpha, self.cfg.train.mixup_alpha)
        other_spec = self._get_spec(other_index)
        other_label_tensor = torch.zeros(self.num_classes, dtype=torch.float)
        other_label_tensor[other_indexes] = 1.0

        return (
            lam * spec + (1 - lam) * other_spec,
            lam * label_tensor + (1 - lam) * other_label_tensor,
            other_index,
            lam,
        )

    def _cutmix(self, spec, label_tensor, class_indexes):
        """
        CutMix: paste a rectangular region from another spectrogram into this one.
        Lambda is drawn from Beta(alpha, alpha) and determines the box size via
        cut_ratio = sqrt(1 - lambda). Labels are mixed proportionally to the actual
        pasted area. Returns the mixed spec, mixed segment label, the pasted time
        range in spectrogram pixels (for frame label computation), and the other
        sample's label.
        """
        class_index_set = set(class_indexes)
        while True:
            other_index = random.randint(0, len(self.class_indexes) - 1)
            other_indexes = self.class_indexes[other_index]
            if (
                not any(i in class_index_set for i in other_indexes)
                and self.noise_class_index not in other_indexes
            ):
                break

        lam = np.random.beta(self.cfg.train.mixup_alpha, self.cfg.train.mixup_alpha)
        other_spec = self._get_spec(other_index)
        other_label = torch.zeros(self.num_classes, dtype=torch.float)
        other_label[other_indexes] = 1.0

        _, freq, time = spec.shape
        cut_ratio = np.sqrt(1 - lam)
        cut_h = int(freq * cut_ratio)
        cut_w = int(time * cut_ratio)

        cx = np.random.randint(freq)
        cy = np.random.randint(time)
        x1 = max(0, cx - cut_h // 2)
        x2 = min(freq, cx + cut_h // 2)
        y1 = max(0, cy - cut_w // 2)
        y2 = min(time, cy + cut_w // 2)

        spec[:, x1:x2, y1:y2] = other_spec[:, x1:x2, y1:y2]

        actual_lam = 1 - (x2 - x1) * (y2 - y1) / (freq * time)
        mixed_label = actual_lam * label_tensor + (1 - actual_lam) * other_label

        return spec, mixed_label, (y1, y2), other_label, other_index, actual_lam

    def _merge_specs(self, spec, label_tensor, class_indexes):
        """
        Given a spectrogram and label, pick another random non-noise spec
        and return the sum of the two, and the sum of their labels.
        """

        # pick a non-noise spectrogram from a different class
        class_index_set = set(class_indexes)
        while True:
            other_index = random.randint(0, len(self.class_indexes) - 1)
            other_indexes = self.class_indexes[other_index]
            if (
                not any(i in class_index_set for i in other_indexes)
                and self.noise_class_index not in other_indexes
            ):
                break

        other_spec = self._get_spec(other_index)
        other_label_tensor = torch.zeros(self.num_classes, dtype=torch.float)
        other_label_tensor[other_indexes] = 1.0

        return spec + other_spec, label_tensor + other_label_tensor, other_index

    def _merge_specs_db(self, idx, spec, label_tensor):
        """Merge disjoint labeled sources at a sampled relative energy level.

        Active-frame energy includes the source's background. This is linear
        feature mixing, not phase-aware waveform mixing. Hard labels retain
        their original timing and strength; missing frame labels use the usual
        full-window fallback. A common normalization follows in the pipeline.
        """
        frames = self._get_frame_labels(idx, label_tensor, False)
        classes = set(self.class_indexes[idx])

        def eligible(i):
            other = self.class_indexes[i]
            return (
                bool(other)
                and self.noise_class_index not in other
                and classes.isdisjoint(other)
            )

        # Fast rejection sampling, with a finite fallback for small datasets.
        other_index = None
        for _ in range(32):
            candidate = random.randrange(len(self.class_indexes))
            if eligible(candidate):
                other_index = candidate
                break
        if other_index is None:
            candidates = [i for i in range(len(self.class_indexes)) if eligible(i)]
            if not candidates:
                return spec, label_tensor, None, frames
            other_index = random.choice(candidates)
        other_spec = self._get_spec(other_index)
        other_label = torch.zeros_like(label_tensor)
        other_label[self.class_indexes[other_index]] = 1
        other_frames = self._get_frame_labels(other_index, other_label, False)
        exponent = 2 if self.cfg.audio.power == 1 else 1

        def energy(x, labels):
            if not np.isfinite(x).all() or (x < 0).any():
                raise ValueError("simple_merge_db requires finite nonnegative features")
            active_frames = torch.nonzero((labels > 0.5).any(dim=1)).flatten().tolist()
            active = np.zeros(x.shape[-1], dtype=bool)
            for frame in active_frames:
                start = math.floor(frame * len(active) / len(labels))
                end = math.ceil((frame + 1) * len(active) / len(labels))
                active[start:end] = True
            if not active.any():
                active[:] = True
            return float(np.mean(x[..., active].astype(np.float64) ** exponent))

        first_energy = energy(spec, frames)
        second_energy = energy(other_spec, other_frames)
        if first_energy <= 0 or second_energy <= 0:
            return spec, label_tensor, None, frames
        attenuation = float(random.choice(self.cfg.train.simple_merge_db))
        target_db = attenuation if random.random() < 0.5 else -attenuation
        log_gain = (
            math.log(second_energy)
            - math.log(first_energy)
            + target_db * math.log(10) / 10
        ) / exponent
        if log_gain >= 0:
            mixed = spec + math.exp(-log_gain) * other_spec
        else:
            mixed = math.exp(log_gain) * spec + other_spec
        return (
            mixed.astype(np.float32),
            torch.maximum(label_tensor, other_label),
            other_index,
            torch.maximum(frames, other_frames),
        )
