"""Core ML export and prediction. Import coremltools only when needed."""

from hashlib import file_digest
from pathlib import Path
import platform
import sys

from britekit.core.exceptions import InferenceError, ModelError


class CoreMLUnavailable(InferenceError):
    """The platform or a model package cannot be used for Core ML scoring."""


def _tools():
    try:
        import coremltools as ct
    except ImportError as exc:
        raise ModelError(
            "Install the Core ML extra with pip install 'britekit[coreml]'"
        ) from exc
    return ct


def _digest(path):
    with open(path, "rb") as f:
        return file_digest(f, "sha256").hexdigest()


def export_package(checkpoint, cfg, batch_size, precision, duration=None):
    """Trace raw logits with the same audio settings as Predictor."""
    import numpy as np
    import torch
    from britekit.models.export_util import fold_scaled_std_convs
    from britekit.models.model_loader import load_from_checkpoint

    ct = _tools()
    model = (
        load_from_checkpoint(str(checkpoint), apply_training_config=False).cpu().eval()
    )
    model.apply_training_config(cfg)
    if duration is not None:
        cfg.audio.spec_duration = duration
    fold_scaled_std_convs(model)

    class Logits(torch.nn.Module):
        def __init__(self):
            super().__init__()
            # Register the inference layers without tracing Lightning trainer properties.
            self.backbone = model.backbone
            self.head = model.head

        def forward(self, x):
            segments, frames = model(x)
            return segments if frames is None else (segments, frames)

    dims = (1, cfg.audio.spec_height, cfg.audio.spec_width)
    wrapper = Logits().eval()
    with torch.no_grad():
        example = torch.rand((min(2, batch_size), *dims))
        traced = torch.jit.trace(wrapper, example, check_trace=False)
        sample = example[:1]
        torch.testing.assert_close(traced(sample), wrapper(sample))
    batch = (
        ct.RangeDim(lower_bound=1, upper_bound=batch_size, default=1)
        if batch_size > 1
        else 1
    )
    names = ["out0", "out1"] if model.use_sed else ["out0"]
    package = ct.convert(
        traced,
        inputs=[ct.TensorType(name="spec", shape=(batch, *dims), dtype=np.float32)],
        outputs=[ct.TensorType(name=name, dtype=np.float32) for name in names],
        convert_to="mlprogram",
        compute_precision=(
            ct.precision.FLOAT16 if precision == "fp16" else ct.precision.FLOAT32
        ),
        minimum_deployment_target=ct.target.macOS14,
        skip_model_load=True,
    )
    package.user_defined_metadata.update(
        {
            "britekit.sha256": _digest(checkpoint),
            "britekit.duration": str(cfg.audio.spec_duration),
            "britekit.batch": str(batch_size),
            "britekit.precision": precision,
        }
    )
    package.save(str(Path(checkpoint).with_suffix(".mlpackage")))


def is_supported() -> bool:
    if sys.platform != "darwin" or platform.machine() != "arm64":
        return False
    major = platform.mac_ver()[0].split(".")[0]
    return major.isdigit() and int(major) >= 14


class CoreMLModel:
    """One compiled package per Predictor and checkpoint, with raw logit outputs."""

    def __init__(self, checkpoint, model, cfg):
        if not is_supported():
            raise CoreMLUnavailable(
                "Core ML prediction requires Apple Silicon and macOS 14 or later"
            )
        units = cfg.infer.coreml_compute_units
        if units not in ("all", "cpu_and_gpu"):
            raise InferenceError(
                "infer.coreml_compute_units must be all or cpu_and_gpu"
            )
        self.cfg = cfg
        self.multi_label = model.multi_label
        self.classes = len(model.train_class_names)
        self.frames = (
            int(cfg.train.sed_fps * cfg.audio.spec_duration) if model.use_sed else None
        )
        self.block_size = cfg.infer.coreml_block_size
        if self.block_size < 1:
            raise InferenceError("infer.coreml_block_size must be positive")
        path = Path(checkpoint).with_suffix(".mlpackage")
        if not path.is_dir():
            raise CoreMLUnavailable(
                f"Missing {path}. Run britekit ckpt-coreml or disable infer.coreml."
            )
        try:
            ct = _tools()
            self.runtime = ct.models.MLModel(
                str(path), compute_units=getattr(ct.ComputeUnit, units.upper())
            )
            # MLModel can return a metadata-only object after a compilation failure.
            self.runtime.get_compiled_model_path()
            metadata = self.runtime.user_defined_metadata
            if (
                metadata.get("britekit.sha256") != _digest(checkpoint)
                or float(metadata.get("britekit.duration", -1))
                != cfg.audio.spec_duration
                or self.block_size > int(metadata.get("britekit.batch", 0))
            ):
                raise CoreMLUnavailable(
                    f"{path} does not match the checkpoint, duration or batch limit. Re-export with britekit ckpt-coreml."
                )
        except InferenceError:
            raise
        except Exception as exc:
            raise CoreMLUnavailable(f"Cannot load {path}: {exc}") from exc

    def predict(self, specs):
        import numpy as np
        import torch

        if torch.is_tensor(specs):
            specs = specs.detach().cpu().numpy()
        segments, frames = [], []
        for start in range(0, len(specs), self.block_size):
            block = np.ascontiguousarray(
                specs[start : start + self.block_size], dtype=np.float32
            )
            outputs = self.runtime.predict({"spec": block})
            segments.append(self._scores(outputs, "out0", (len(block), self.classes)))
            if self.frames is not None:
                frames.append(
                    self._scores(
                        outputs, "out1", (len(block), self.classes, self.frames)
                    )
                )
        return np.concatenate(segments), np.concatenate(frames) if frames else None

    def _scores(self, outputs, name, shape):
        import numpy as np
        from scipy.special import expit, softmax

        if name not in outputs or outputs[name].shape != shape:
            raise InferenceError(f"Expected Core ML output {name} with shape {shape}")
        logits = np.asarray(outputs[name], dtype=np.float32)
        if not self.multi_label:
            return softmax(logits, axis=1)
        w = np.asarray(self.cfg.infer.scaling_coefficient, dtype=np.float32)
        b = np.asarray(self.cfg.infer.scaling_intercept, dtype=np.float32)
        if logits.ndim == 3:
            w, b = w[..., None], b[..., None]
        return expit(logits * w + b)
