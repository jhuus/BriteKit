import lightning.pytorch as pl
import pytest
from timm.models.iformer import ConvBlock
import torch
from torch.nn import functional as F

from britekit.core.base_config import BaseConfig
from britekit.core.config_loader import set_base_config
from britekit.models import model_loader
from britekit.models.iformer import IFormerModel


@pytest.fixture(autouse=True)
def config(monkeypatch):
    cfg = BaseConfig()
    cfg.audio.spec_height = 192
    cfg.audio.spec_width = 384
    cfg.audio.spec_duration = 3
    cfg.train.sed_fps = 4
    cfg.train.head_type = "prototype_sed"
    cfg.train.prototypes_per_class = 20
    cfg.train.hidden_channels = 8
    set_base_config(cfg)
    monkeypatch.setattr(model_loader, "get_device", lambda: "cpu")
    old_threads = torch.get_num_threads()
    torch.set_num_threads(1)
    yield cfg
    torch.set_num_threads(old_threads)
    set_base_config(BaseConfig())


def new_model(config, model_type="iformer.1"):
    config.train.model_type = model_type
    return model_loader.load_new_model(
        [f"Class {i}" for i in range(30)],
        [str(i) for i in range(30)],
        [""] * 30,
        [""] * 30,
        100,
    )


def save_checkpoint(model, path):
    checkpoint = dict(
        epoch=0,
        state_dict=model.state_dict(),
        hyper_parameters=dict(model.hparams),
        **{"pytorch-lightning_version": pl.__version__},
    )
    model.on_save_checkpoint(checkpoint)
    torch.save(checkpoint, path)


@pytest.mark.parametrize(
    "model_type,backbone_params",
    [
        ("iformer.1", 996_704),
        ("iformer.2", 1_987_760),
        ("iformer.3", 3_037_644),
        ("iformer.4", 3_978_324),
        ("iformer.4.5", 4_516_236),
        ("iformer.5", 5_032_216),
        ("iformer.6", 5_958_104),
    ],
)
def test_variant_shapes_parameters_and_training(config, model_type, backbone_params):
    model = new_model(config, model_type)
    assert isinstance(model, IFormerModel)
    assert sum(p.numel() for p in model.backbone.parameters()) == backbone_params
    inputs = torch.randn(2, 1, 192, 384, requires_grad=True)
    clip, frames = model(inputs)
    assert clip.shape == (2, 30)
    assert frames.shape == (2, 30, 12)
    loss = F.binary_cross_entropy_with_logits(clip, torch.rand_like(clip))
    loss += 0.2 * F.binary_cross_entropy_with_logits(frames, torch.rand_like(frames))
    loss.backward()
    assert torch.isfinite(loss)
    assert torch.isfinite(inputs.grad).all()
    assert inputs.grad.abs().sum() > 0
    assert model.head.prototypes.grad.abs().sum() > 0

    assert model.backbone.stages[2].blocks[-1].embedding.grad.abs().sum() > 0


@pytest.mark.parametrize("size", [1, 2, 3, 4, 4.5, 5, 6])
def test_spectrogram_architecture(config, size):
    backbone = new_model(config, f"iformer.{size}").backbone.eval()
    assert backbone.stem.conv1.c.kernel_size == (5, 3)
    assert backbone.stem.conv2.c.kernel_size == (5, 3)
    for i, width in enumerate((5, 3, 3)):
        for block in backbone.stages[i].blocks:
            if isinstance(block, ConvBlock):
                layers = block.mixer.module
                assert layers[0].c.kernel_size == (7, width)
                assert layers[1].c.out_channels == layers[0].c.in_channels * (
                    3 if i == 2 else 4
                )
    with torch.no_grad():
        for height, width in [(192, 384), (128, 480)]:
            features = backbone(torch.randn(1, 1, height, width))
            assert features.shape == (
                1,
                backbone.num_features,
                height // 32,
                width // 16,
            )


@pytest.mark.parametrize("name", ["iformer.2", "iformer.6"])
def test_checkpoint_roundtrip(config, tmp_path, name):
    if name == "iformer.6":
        config.train.head_type = None
    model = new_model(config, name).eval()
    path = tmp_path / "iformer.ckpt"
    save_checkpoint(model, path)
    config.train.model_type = "effnet.1"
    loaded = model_loader.load_from_checkpoint(str(path)).eval()
    inputs = torch.randn(1, 1, 192, 384)
    with torch.no_grad():
        torch.testing.assert_close(loaded(inputs), model(inputs))
