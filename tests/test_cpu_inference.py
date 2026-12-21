import numpy as np
import pytest
import torch

from britekit.core.audio import Audio
from britekit.core.base_config import BaseConfig
from britekit.core.predictor import Predictor, _apply_audio_power, _compile_openvino


def test_cpu_mel_matches_dense_across_blocks_and_config_changes():
    cfg = BaseConfig()
    audio = Audio(device="cpu", cfg=cfg)
    audio.use_sparse_mel = True
    rng = np.random.default_rng(42)
    for height, count, seconds in [(128, 2, 9), (64, 1, 1)]:
        cfg.audio.spec_height = height
        audio.set_config(cfg)
        signals = rng.standard_normal(
            (count, seconds * cfg.audio.sampling_rate), dtype=np.float32
        )
        expected = audio.mel_transform(torch.from_numpy(signals)).numpy()
        actual = audio._compute_spectrogram_batch(signals, "mel")
        np.testing.assert_allclose(actual, expected, rtol=1e-6, atol=1e-7)


def test_audio_power_preserves_normalized_specs():
    specs = np.linspace(0, 1, 100, dtype=np.float32)
    original = specs.copy()
    result = _apply_audio_power(specs, 0.7)
    np.testing.assert_allclose(result, original**0.7, rtol=2e-7)
    np.testing.assert_array_equal(specs, original)
    assert _apply_audio_power(specs, 1) is specs


@pytest.mark.parametrize("dynamic", [True, False])
def test_openvino_tail_and_legacy_reshape(tmp_path, dynamic):
    ov = pytest.importorskip("openvino")
    ops = ov.opset13
    param = ops.parameter([100, 1, 2, 3], np.float32)
    # A fixed internal reshape with special_zero disabled cannot be adapted.
    frames = ops.reshape(param, ops.constant([100, 2, -1]), dynamic)
    segments = ops.reduce_mean(frames, ops.constant([2]), False)
    path = str(tmp_path / "fixed.xml")
    ov.serialize(ov.Model([segments, frames], [param]), path)
    model = _compile_openvino(ov.Core(), path)
    assert model.input().partial_shape[0].is_dynamic == dynamic
    predictor = Predictor.__new__(Predictor)
    predictor.cfg = BaseConfig()
    predictor.cfg.infer.scaling_coefficient = 1.0
    predictor.cfg.infer.scaling_intercept = 0.0
    batches = []

    class TrackedModel:
        def __getattr__(self, name):
            return getattr(model, name)

        def __call__(self, block):
            batches.append(len(block))
            return model(block)

    predictor.models = [TrackedModel(), TrackedModel()]
    specs = np.linspace(-1, 1, 606, dtype=np.float32).reshape(101, 1, 2, 3)
    scores, frame_scores = predictor._get_openvino_scores(specs, max_models=1)
    assert batches == ([100, 1] if dynamic else [100, 100])
    assert len(scores) == len(frame_scores) == 1
    expected = torch.from_numpy(specs[:, 0])
    np.testing.assert_allclose(scores[0], expected.mean(2).sigmoid().numpy(), atol=1e-6)
    np.testing.assert_allclose(frame_scores[0], expected.sigmoid().numpy(), atol=1e-6)
