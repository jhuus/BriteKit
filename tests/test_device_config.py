from unittest.mock import MagicMock

import lightning.pytorch as pl
import pytest
import torch

from britekit.core import config_loader, util
from britekit.core.base_config import BaseConfig
from britekit.core.trainer import Trainer


@pytest.fixture
def cfg(monkeypatch):
    config = BaseConfig()
    monkeypatch.setattr(config_loader, "_base_config", config)
    return config


@pytest.mark.parametrize("device", ["cpu", "cuda", "cuda:1", "mps"])
def test_explicit_device_from_yaml(cfg, tmp_path, monkeypatch, device):
    path = tmp_path / "config.yaml"
    path.write_text(f"misc:\n  device: {device}\n")
    config_loader.get_config(str(path))
    # Explicit selection must work without probing or allocating on the hardware.
    monkeypatch.setattr(
        torch.cuda, "is_available", MagicMock(side_effect=AssertionError)
    )
    assert util.get_device() == device


@pytest.mark.parametrize(
    "cuda, mps, expected",
    [(True, True, "cuda"), (False, True, "mps"), (False, False, "cpu")],
)
def test_null_device_auto_selects(cfg, monkeypatch, cuda, mps, expected):
    config_loader.get_config_with_dict({"misc": {"device": None}})
    monkeypatch.setattr(torch.cuda, "is_available", lambda: cuda)
    monkeypatch.setattr(torch.backends.mps, "is_available", lambda: mps)
    assert util.get_device() == expected


def test_cpu_device_overrides_available_gpu(cfg, monkeypatch):
    cfg.misc.device = "cpu"
    monkeypatch.setattr(torch.cuda, "is_available", lambda: True)
    monkeypatch.setattr(torch.backends.mps, "is_available", lambda: True)
    assert util.get_device() == "cpu"


def test_invalid_device_raises(cfg):
    cfg.misc.device = "invalid"
    with pytest.raises(RuntimeError):
        util.get_device()


@pytest.mark.parametrize("method", ["run", "find_lr"])
@pytest.mark.parametrize(
    "device, accelerator, devices",
    [
        ("cpu", "cpu", 1),
        ("cuda", "cuda", 1),
        ("cuda:1", "cuda", [1]),
        ("mps", "mps", 1),
    ],
)
def test_lightning_uses_configured_device(
    cfg, monkeypatch, tmp_path, method, device, accelerator, devices
):
    cfg.misc.device = device
    monkeypatch.chdir(tmp_path)
    monkeypatch.setattr("britekit.core.data_module.DataModule", MagicMock())

    class TrainerCreated(Exception):
        pass

    trainer_mock = MagicMock(side_effect=TrainerCreated)
    monkeypatch.setattr(pl, "Trainer", trainer_mock)
    with pytest.raises(TrainerCreated):
        getattr(Trainer(), method)()
    assert trainer_mock.call_args.kwargs["accelerator"] == accelerator
    assert trainer_mock.call_args.kwargs["devices"] == devices
