#!/usr/bin/env python3

from dataclasses import dataclass
from typing import List, Optional

import timm
from timm.models.iformer import ConvBlock, ConvNorm
import torch
from torch.nn import functional as F
from torch import nn

from britekit.models.base_model import BaseModel
from britekit.models.head_factory import make_head


@dataclass(frozen=True)
class _Experiment:
    short_kernels: bool = False
    narrow_expansion: bool = False
    double_time: bool = False
    frequency: bool = False


class _FrequencyEmbedding(nn.Module):
    def __init__(self, channels: int):
        super().__init__()
        # Stage 3 has 12 rows for a 192-bin input. Keep checkpoint shapes
        # independent of the spectrogram height active when loading.
        self.embedding = nn.Parameter(torch.zeros(1, channels, 12))

    def forward(self, x):
        bias = F.interpolate(
            self.embedding, size=x.shape[2], mode="linear", align_corners=False
        )
        return x + bias.to(dtype=x.dtype).unsqueeze(-1)


def _shorten(conv: nn.Conv2d, width: int) -> None:
    # Keep the center of timm's initialized kernel and its frequency padding.
    start = (conv.kernel_size[1] - width) // 2
    conv.weight = nn.Parameter(conv.weight.detach()[..., start : start + width].clone())
    conv.kernel_size = (conv.kernel_size[0], width)
    assert isinstance(conv.padding, tuple)
    conv.padding = (conv.padding[0], width // 2)


def _configure_experiment(backbone, options: _Experiment) -> None:
    if options.short_kernels:
        _shorten(backbone.stem.conv1.c, 3)
        _shorten(backbone.stem.conv2.c, 3)
        for stage, width in zip(backbone.stages, (5, 3, 3)):
            for block in stage.blocks:
                if isinstance(block, ConvBlock):
                    assert isinstance(block.mixer.module, nn.Sequential)
                    _shorten(block.mixer.module[0].c, width)

    stage3 = backbone.stages[2]
    channels = backbone.feature_info[2]["num_chs"]
    if options.narrow_expansion:
        # Replace only the pointwise pair, retaining residuals and drop path.
        for block in stage3.blocks:
            if isinstance(block, ConvBlock):
                layers = block.mixer.module
                assert isinstance(layers, nn.Sequential)
                layers[1] = ConvNorm(channels, 3 * channels)
                layers[3] = ConvNorm(3 * channels, channels)
                for layer in (layers[1], layers[3]):
                    nn.init.trunc_normal_(layer.c.weight, std=0.02)

    if options.double_time:
        backbone.stages[3].downsample.c.stride = (2, 1)
    if options.frequency:
        stage3.blocks.append(_FrequencyEmbedding(channels))


class IFormerModel(BaseModel):
    """Width-scaled iFormer-S models for single-channel spectrograms."""

    def __init__(
        self,
        model_type: str,
        head_type: Optional[str],
        hidden_channels: int,
        train_class_names: List[str],
        train_class_codes: List[str],
        train_class_alt_names: List[str],
        train_class_alt_codes: List[str],
        num_train_specs: int,
        multi_label: bool,
        prototypes_per_class: int = 5,
        lse_temp: float = 0.5,
        temporal_pooling: str = "logsumexp",
        **kwargs,
    ):
        super().__init__(
            model_type,
            head_type,
            hidden_channels,
            train_class_names,
            train_class_codes,
            train_class_alt_names,
            train_class_alt_codes,
            num_train_specs,
            multi_label,
            prototypes_per_class,
            lse_temp,
            temporal_pooling,
        )

        if model_type not in MODEL_REGISTRY:
            raise ValueError(f"Unknown model type: {model_type}")

        two_way = kwargs.pop("two_way", True)
        self.backbone = timm.create_model(
            "iformer_s",
            pretrained=False,
            dims=MODEL_REGISTRY[model_type],
            in_chans=1,
            num_classes=self.num_classes if head_type is None else 0,
            global_pool="avg" if head_type is None else "",
            **kwargs,
        )
        if model_type in EXPERIMENTS:
            _configure_experiment(self.backbone, EXPERIMENTS[model_type])
        if head_type is None:
            self.head = nn.Identity()
        else:
            self.head = make_head(
                head_type,
                self.backbone.num_features,
                hidden_channels,
                self.num_classes,
                drop_rate=kwargs.get("drop_rate", 0.0),
                lse_temp=lse_temp,
                temporal_pooling=temporal_pooling,
                prototypes_per_class=prototypes_per_class,
                two_way=two_way,
            )


# Stage widths and backbone parameter counts with one input channel and no head.
MODEL_REGISTRY = {
    "iformer.1": (16, 32, 64, 136),  # 988,680
    "iformer.2": (16, 40, 96, 184),  # 1,976,616
    "iformer.3": (24, 48, 120, 224),  # 3,007,708
    "iformer.4": (24, 48, 144, 248),  # 4,027,684
    "iformer.5": (32, 56, 160, 280),  # 5,037,248
    "iformer.6": (32, 64, 176, 320),  # 6,240,928 (timm iformer_s)
}

# Four individual changes followed by combinations on the same width baseline.
EXPERIMENTS = {
    "iformer.3.1": _Experiment(short_kernels=True),
    "iformer.3.2": _Experiment(narrow_expansion=True),
    "iformer.3.3": _Experiment(double_time=True),
    "iformer.3.4": _Experiment(frequency=True),
    "iformer.3.5": _Experiment(short_kernels=True, narrow_expansion=True),
    "iformer.3.6": _Experiment(
        short_kernels=True, narrow_expansion=True, double_time=True
    ),
    "iformer.3.7": _Experiment(
        short_kernels=True, narrow_expansion=True, frequency=True
    ),
    "iformer.3.8": _Experiment(
        short_kernels=True, narrow_expansion=True, double_time=True, frequency=True
    ),
}
MODEL_REGISTRY.update(dict.fromkeys(EXPERIMENTS, MODEL_REGISTRY["iformer.3"]))
