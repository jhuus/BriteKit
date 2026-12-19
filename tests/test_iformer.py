import lightning.pytorch as pl
import pytest
import timm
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
        ("iformer.1", 988_680),
        ("iformer.2", 1_976_616),
        ("iformer.3", 3_007_708),
        ("iformer.4", 4_027_684),
        ("iformer.5", 5_037_248),
        ("iformer.6", 6_240_928),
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


def test_baseline_matches_timm(config):
    config.train.head_type = None
    torch.manual_seed(99)
    backbone = new_model(config, "iformer.6").backbone.eval()
    torch.manual_seed(99)
    reference = timm.create_model("iformer_s", in_chans=1, num_classes=30).eval()
    inputs = torch.randn(1, 1, 192, 384)
    with torch.no_grad():
        torch.testing.assert_close(backbone(inputs), reference(inputs))


@pytest.mark.parametrize("name", ["iformer.2", "iformer.3.8"])
def test_checkpoint_roundtrip(config, tmp_path, name):
    model = new_model(config, name).eval()
    path = tmp_path / "iformer.ckpt"
    save_checkpoint(model, path)
    config.train.model_type = "effnet.1"
    loaded = model_loader.load_from_checkpoint(str(path)).eval()
    inputs = torch.randn(1, 1, 192, 384)
    with torch.no_grad():
        torch.testing.assert_close(loaded(inputs), model(inputs))


@pytest.mark.parametrize("variant", range(1, 9))
def test_experiment(config, variant):
    model = new_model(config, f"iformer.3.{variant}")
    backbone = model.backbone
    short = variant in (1, 5, 6, 7, 8)
    narrow = variant in (2, 5, 6, 7, 8)
    double = variant in (3, 6, 8)
    frequency = variant in (4, 7, 8)
    assert backbone.stem.conv1.c.kernel_size == (5, 3 if short else 5)
    for i, width in enumerate((5, 3, 3)):
        layers = backbone.stages[i].blocks[0].mixer.module
        assert layers[0].c.kernel_size == (7, width if short else 7)
        assert layers[1].c.out_channels == layers[0].c.in_channels * (
            3 if i == 2 and narrow else 4
        )
    features = backbone(torch.randn(2, 1, 192, 384))
    assert features.shape == (2, 224, 6, 24 if double else 12)
    clip, frames = model(torch.randn(2, 1, 128, 480))
    assert frames.shape == (2, 30, 12)
    (clip.mean() + frames.mean()).backward()
    last = backbone.stages[2].blocks[-1]
    assert hasattr(last, "embedding") == frequency
    if frequency:
        assert last.embedding.grad.abs().sum() > 0
