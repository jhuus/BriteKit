from types import SimpleNamespace
from unittest.mock import Mock, patch

import numpy as np
import pytest
import torch
from click.testing import CliRunner

from britekit.cli import cli
from britekit.commands import ckpt_coreml
from britekit.core.base_config import BaseConfig
from britekit.core.exceptions import InferenceError, InputError
from britekit.core.predictor import Predictor
from britekit.models import coreml


@pytest.mark.parametrize(
    "system,machine,version,expected",
    [
        ("darwin", "arm64", "14.0", None),
        ("darwin", "arm64", "13.6", False),
        ("darwin", "x86_64", "14.0", False),
        ("darwin", "arm64", "", False),
        ("linux", "arm64", "", False),
    ],
)
def test_platform_default(monkeypatch, system, machine, version, expected):
    monkeypatch.setattr(coreml, "sys", SimpleNamespace(platform=system))
    monkeypatch.setattr(coreml.platform, "machine", lambda: machine)
    monkeypatch.setattr(coreml.platform, "mac_ver", lambda: (version, (), machine))
    assert BaseConfig().infer.coreml is expected


def test_export_cli(tmp_path):
    for name in ["b.ckpt", "a.ckpt", "skip.onnx"]:
        (tmp_path / name).touch()
    with patch.object(coreml, "export_package") as export:
        result = CliRunner().invoke(
            cli,
            [
                "ckpt-coreml",
                "-i",
                str(tmp_path),
                "--batch-size",
                "8",
                "--precision",
                "fp32",
                "--duration",
                "4",
            ],
        )
    assert result.exit_code == 0, result.output
    assert [c.args[0].name for c in export.call_args_list] == ["a.ckpt", "b.ckpt"]
    assert export.call_args.args[2:] == (8, "fp32", 4.0)
    with pytest.raises(InputError):
        ckpt_coreml(str(tmp_path), batch_size=0)


@pytest.fixture
def package(tmp_path, monkeypatch):
    checkpoint = tmp_path / "test.ckpt"
    checkpoint.write_bytes(b"model")
    checkpoint.with_suffix(".mlpackage").mkdir()
    monkeypatch.setattr(coreml, "is_supported", lambda: True)
    cfg = BaseConfig()
    cfg.infer.coreml_block_size = 2
    cfg.audio.spec_duration = 3
    cfg.train.sed_fps = 4
    model = SimpleNamespace(
        train_class_names=["A", "B"], multi_label=True, use_sed=True
    )
    runtime = Mock(
        user_defined_metadata={
            "britekit.sha256": coreml._digest(checkpoint),
            "britekit.duration": "3",
            "britekit.batch": "2",
        }
    )
    tools = Mock()
    tools.models.MLModel.return_value = runtime
    monkeypatch.setattr(coreml, "_tools", lambda: tools)
    return checkpoint, model, cfg, tools


@pytest.mark.parametrize(
    "sed,multi", [(True, True), (True, False), (False, False), (False, True)]
)
def test_predictor_coreml_batches_and_calibration(package, sed, multi):
    checkpoint, model, cfg, tools = package
    model.use_sed = sed
    model.multi_label = multi
    cfg.infer.scaling_coefficient = 2.0
    cfg.infer.scaling_intercept = -1.0
    cfg.infer.coreml_compute_units = "cpu_and_gpu"

    def run(inputs):
        x = inputs["spec"]
        assert x.dtype == np.float32 and x.flags.c_contiguous
        logits = x[:, 0, :, 0]
        result = {"out0": logits}
        if sed:
            result["out1"] = np.repeat(logits[:, :, None], 12, axis=2)
        return result

    runtime = tools.models.MLModel.return_value
    runtime.predict.side_effect = run
    p = Predictor.__new__(Predictor)
    p.device = "mps"
    p.ov = None
    p.cfg = cfg
    p.models = [model, model]
    p._coreml_models = [coreml.CoreMLModel(checkpoint, model, cfg)] * 2
    specs = np.arange(6).reshape(3, 1, 2, 1)
    scores, frames = p.get_block_scores(specs, [0, 3, 6], 9, max_models=1)
    assert [len(c.args[0]["spec"]) for c in runtime.predict.call_args_list] == [2, 1]
    logits = torch.Tensor(specs[:, 0, :, 0])
    expected = (
        torch.sigmoid(logits * 2 - 1) if multi else torch.softmax(logits, dim=1)
    ).numpy()
    np.testing.assert_allclose(scores, expected, atol=1e-6)
    if sed:
        np.testing.assert_allclose(frames, np.repeat(expected, 12, axis=0), atol=1e-6)
    else:
        assert frames is None
    overlap = p._predict_overlapping_frames(model, specs, 1, False)
    np.testing.assert_allclose(
        overlap, np.repeat(expected[:, :, None], 12, axis=2), atol=1e-6
    )
    tools.models.MLModel.assert_called_once_with(
        str(checkpoint.with_suffix(".mlpackage")),
        compute_units=tools.ComputeUnit.CPU_AND_GPU,
    )


def test_reject_invalid_package_and_units(package):
    checkpoint, model, cfg, tools = package
    cfg.infer.coreml_compute_units = "cpu_only"
    with pytest.raises(InferenceError, match="compute_units"):
        coreml.CoreMLModel(checkpoint, model, cfg)
    tools.models.MLModel.assert_not_called()
    cfg.infer.coreml_compute_units = "all"
    cfg.infer.coreml_block_size = 3
    with pytest.raises(InferenceError, match="Re-export"):
        coreml.CoreMLModel(checkpoint, model, cfg)
    cfg.infer.coreml_block_size = 2
    checkpoint.write_bytes(b"changed")
    with pytest.raises(InferenceError, match="Re-export"):
        coreml.CoreMLModel(checkpoint, model, cfg)
    checkpoint.with_suffix(".mlpackage").rmdir()
    with pytest.raises(InferenceError, match="Missing"):
        coreml.CoreMLModel(checkpoint, model, cfg)


def test_package_export_and_native_parity_on_mac(tmp_path):
    ct = pytest.importorskip("coremltools")
    import lightning.pytorch as pl
    from britekit.core import config_loader
    from britekit.models import model_loader

    cfg = BaseConfig()
    cfg.audio.spec_height = 64
    cfg.audio.spec_width = 96
    cfg.train.model_type = "effnet.1"
    cfg.train.head_type = "temporal_sed"
    cfg.infer.coreml_block_size = 2
    path = tmp_path / "mac.ckpt"
    with (
        patch.object(config_loader, "_base_config", cfg),
        patch.object(model_loader, "get_device", return_value="cpu"),
    ):
        model = model_loader.load_new_model(
            ["A", "B"], ["A", "B"], ["", ""], ["", ""], 2
        ).eval()
        data = {
            "epoch": 0,
            "state_dict": model.state_dict(),
            "hyper_parameters": dict(model.hparams),
            "pytorch-lightning_version": pl.__version__,
        }
        model.on_save_checkpoint(data)
        torch.save(data, path)
        ckpt_coreml(str(path), precision="fp32")
        package = ct.models.MLModel(
            str(path.with_suffix(".mlpackage")), skip_model_load=True
        )
        description = package.get_spec().description
        assert [o.name for o in description.output] == ["out0", "out1"]
        bounds = description.input[0].type.multiArrayType.shapeRange.sizeRanges[0]
        assert (bounds.lowerBound, bounds.upperBound) == (1, 2)
        assert package.user_defined_metadata["britekit.sha256"] == coreml._digest(path)
        if not coreml.is_supported():
            return
        p = Predictor(str(path), cfg=cfg)
        assert p.cfg.infer.coreml is True
        x = torch.rand(3, 1, 64, 96)
        expected = model.predict(x, "cpu")
        actual = p._coreml_models[0].predict(x)
        for result, reference in zip(actual, expected):
            np.testing.assert_allclose(result, reference, rtol=1e-3, atol=1e-4)


@pytest.fixture
def predictor_package(package, monkeypatch):
    from britekit.core.util import cfg_to_pure

    checkpoint, model, cfg, tools = package
    model.training_cfg = cfg_to_pure(cfg)
    model.train_class_codes = ["A", "B"]
    model.train_class_alt_names = ["A", "B"]
    model.train_class_alt_codes = ["A", "B"]
    model.eval = Mock(return_value=model)
    model.to = Mock(return_value=model)
    model.set_config = Mock()
    model.apply_training_config = Mock()
    monkeypatch.setattr(
        "britekit.models.model_loader.load_from_checkpoint", Mock(return_value=model)
    )
    runtime = tools.models.MLModel.return_value
    runtime.predict.return_value = {
        "out0": np.zeros((1, 2), np.float32),
        "out1": np.zeros((1, 2, 12), np.float32),
    }
    return checkpoint, model, cfg, tools


@pytest.mark.parametrize(
    "device, setting", [("mps", None), ("mps:0", None), ("cpu", True)]
)
def test_predictor_loads_only_selected_packages(predictor_package, device, setting):
    checkpoint, _, cfg, tools = predictor_package
    (checkpoint.parent / "z-unused.ckpt").touch()
    cfg.infer.max_models = 1
    if setting is not None:
        cfg.infer.coreml = setting
    p = Predictor(str(checkpoint.parent), device=device, cfg=cfg)
    assert p.cfg.infer.coreml is True
    assert cfg.infer.coreml is setting
    assert p.model_paths == [str(checkpoint)]
    scores, _ = p.get_block_scores(np.zeros((1, 1, 128, 480), np.float32))
    np.testing.assert_array_equal(scores, [[0.5, 0.5]])
    tools.models.MLModel.assert_called_once_with(
        str(checkpoint.with_suffix(".mlpackage")), compute_units=tools.ComputeUnit.ALL
    )


@pytest.mark.parametrize("device", ["cuda", "cpu:0", "mps"])
def test_non_mps_and_explicit_opt_out_use_torch(predictor_package, device):
    checkpoint, _, cfg, tools = predictor_package
    if device == "mps":
        cfg.infer.coreml = False
    p = Predictor(str(checkpoint), device=device, cfg=cfg)
    assert p.cfg.infer.coreml is False
    assert p._coreml_models is None
    tools.models.MLModel.assert_not_called()


@pytest.mark.parametrize(
    "problem", ["platform", "tools", "missing", "stale", "load", "compile"]
)
def test_auto_falls_back_for_entire_ensemble_but_true_requires_coreml(
    predictor_package, monkeypatch, problem
):
    checkpoint, model, cfg, tools = predictor_package
    if problem == "platform":
        monkeypatch.setattr(coreml, "is_supported", lambda: False)
    elif problem == "tools":
        monkeypatch.setattr(coreml, "_tools", Mock(side_effect=ImportError))
    elif problem == "missing":
        (checkpoint.parent / "z-missing.ckpt").touch()
    elif problem == "stale":
        checkpoint.write_bytes(b"changed")
    elif problem == "load":
        tools.models.MLModel.side_effect = RuntimeError("Cannot load")
    else:
        tools.models.MLModel.return_value.get_compiled_model_path.side_effect = (
            RuntimeError("Cannot compile")
        )

    p = Predictor(str(checkpoint.parent), device="mps", cfg=cfg)
    assert p.cfg.infer.coreml is False
    assert cfg.infer.coreml is None
    assert p._coreml_models is None
    model.predict = Mock(return_value=(np.zeros((1, 2)), None))
    p.get_block_scores(np.zeros((1, 1, 128, 480), np.float32))
    assert model.predict.call_count == len(p.models)
    cfg.infer.coreml = True
    with pytest.raises(InferenceError):
        Predictor(str(checkpoint.parent), device="mps", cfg=cfg)


def test_auto_does_not_hide_invalid_settings(predictor_package):
    checkpoint, _, cfg, _ = predictor_package
    cfg.infer.coreml_compute_units = "bad"
    with pytest.raises(InferenceError, match="compute_units"):
        Predictor(str(checkpoint), device="mps", cfg=cfg)
