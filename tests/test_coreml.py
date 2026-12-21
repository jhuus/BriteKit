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


def test_export_cli(tmp_path):
    assert not BaseConfig().infer.coreml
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
    cfg = BaseConfig()
    cfg.infer.coreml = True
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
    monkeypatch.setattr(coreml, "_supported", lambda: True)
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
        if not coreml._supported():
            return
        cfg.infer.coreml = True
        p = Predictor(str(path), cfg=cfg)
        x = torch.rand(3, 1, 64, 96)
        expected = model.predict(x, "cpu")
        actual = p._coreml_models[0].predict(x)
        for result, reference in zip(actual, expected):
            np.testing.assert_allclose(result, reference, rtol=1e-3, atol=1e-4)


def test_predictor_loads_only_selected_packages(package, monkeypatch):
    from britekit.core.util import cfg_to_pure

    checkpoint, model, cfg, tools = package
    (checkpoint.parent / "z-unused.ckpt").touch()
    cfg.infer.max_models = 1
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
    p = Predictor(str(checkpoint.parent), device="cpu", cfg=cfg)
    assert p.model_paths == [str(checkpoint)]
    scores, _ = p.get_block_scores(np.zeros((1, 1, 128, 480), np.float32))
    np.testing.assert_array_equal(scores, [[0.5, 0.5]])
    tools.models.MLModel.assert_called_once_with(
        str(checkpoint.with_suffix(".mlpackage")), compute_units=tools.ComputeUnit.ALL
    )
