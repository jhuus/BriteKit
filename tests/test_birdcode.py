import sys
from types import SimpleNamespace

import numpy as np
import pytest

from britekit.core import birdcode
from britekit.core.predictor import Predictor


@pytest.mark.parametrize("bundled", [False, True])
def test_detector_loader_uses_bundled_convnext_config(tmp_path, monkeypatch, bundled):
    backbone = tmp_path / "convnext-config.json"
    if bundled:
        backbone.write_text("{}")
    detector = SimpleNamespace(eval=lambda: detector, to=lambda _: detector)
    calls = []

    def load(model_dir, config, *, backbone_config_path=None):
        calls.append((model_dir, config, backbone_config_path))
        return detector

    monkeypatch.setitem(
        sys.modules,
        "sound_event_detection.models",
        SimpleNamespace(FrameDetector=SimpleNamespace(from_checkpoint_dir=load)),
    )
    assert birdcode._load_detector(tmp_path, "cpu") is detector
    assert calls == [
        (
            tmp_path / "checkpoint",
            tmp_path / "config.json",
            backbone if bundled else None,
        )
    ]


@pytest.fixture
def backend(monkeypatch):
    class Detector:
        labels = ["a", "b", "c"]
        sample_rate = 32000
        frame_rate = 7.6
        window_duration = 5

        padded_lengths = []

        def run(self, audio, *, batch_size, device, overlap):
            assert audio.shape[0] == 1 and overlap == 0.5
            self.padded_lengths.append(audio.shape[1])
            frames = round(audio.shape[1] / self.sample_rate * self.frame_rate)
            even = 1 - (np.arange(frames) % 2)
            preds = np.column_stack((even, 1 - even, np.full(frames, 0.25)))
            return SimpleNamespace(
                predictions=preds[None].astype(np.float32),
                frame_rate=self.frame_rate,
                class_names=self.labels,
            )

    detector = Detector()
    monkeypatch.setattr(birdcode, "_load_detector", lambda *args: detector)
    return detector


def _predictor():
    return birdcode.BirdCodePredictor(
        "unused",
        ["unknown", "direct", "disabled", "combined"],
        {
            "direct": {"enabled": True, "labels": ["c"], "aggregation": "direct"},
            "disabled": {"enabled": False, "labels": ["b"], "aggregation": "direct"},
            "combined": {
                "enabled": True,
                "labels": ["a", "b"],
                "aggregation": "maximum",
            },
        },
    )


@pytest.mark.parametrize("shared", [False, True])
def test_britekit_pcm_preserves_birdcode_downmix_and_sample_rate(
    monkeypatch, backend, shared
):
    left = np.full(8000, -0.25, dtype=np.float32)
    right = np.full(8000, 0.75, dtype=np.float32)
    decoded = (np.stack([left, right]), 16000)
    calls = []
    monkeypatch.setattr(
        birdcode, "decode_audio", lambda path: (calls.append(path) or decoded)
    )

    def resample(mono, rate, target_rate):
        np.testing.assert_array_equal(mono, 0.25)
        assert (rate, target_rate) == (16000, 32000)
        return np.repeat(mono, 2), len(mono) / rate

    monkeypatch.setattr(birdcode, "_resample_audio", resample)
    result = _predictor().get_frame_map(
        "recording.wav", decoded_audio=decoded if shared else None
    )

    assert result.duration_seconds == decoded[0].shape[-1] / decoded[1]
    assert result.scores.shape == (2, 4)
    np.testing.assert_array_equal(result.frame_coverage, True)
    assert calls == ([] if shared else ["recording.wav"])


@pytest.mark.parametrize(
    "samples, expected_frames, padded_samples",
    [
        (3999, 0, None),
        (4000, 0, None),  # Nearest-frame tie rounds to even.
        (4001, 1, 160000),
        (11999, 1, 160000),
        (12000, 2, 160000),
        (159999, 20, 160000),
        (160000, 20, 160000),
        (160001, 20, 240000),
        (170000, 21, 240000),  # A final bin backed by only some real audio.
        (250000, 31, 320000),
    ],
)
def test_frame_count_and_padding_match_recording_grid(
    monkeypatch, backend, samples, expected_frames, padded_samples
):
    monkeypatch.setattr(
        birdcode,
        "decode_audio",
        lambda *args: (np.ones((1, samples), dtype=np.float32), 32000),
    )
    result = _predictor().get_frame_map("unused.wav")

    native_predictor = Predictor.__new__(Predictor)
    native_predictor.cfg = SimpleNamespace(train=SimpleNamespace(sed_fps=4))
    reference = native_predictor.to_global_frames(
        np.ones((1, 4, 38), dtype=np.float32), [0], samples / 32000
    )
    assert result.scores.shape == reference.shape == (expected_frames, 4)
    np.testing.assert_array_equal(result.frame_coverage, True)
    np.testing.assert_array_equal(result.class_coverage, [False, True, False, True])
    np.testing.assert_array_equal(result.scores[:, [0, 2]], 0)
    np.testing.assert_allclose(result.scores[:, 1], 0.25)
    assert backend.padded_lengths == (
        [] if padded_samples is None else [padded_samples]
    )


def test_duration_weighted_pooling_uses_real_audio_then_takes_class_max(
    monkeypatch, backend
):
    # 0.39 s has a second grid bin, but only 0.14 s of audio in that bin.
    monkeypatch.setattr(
        birdcode,
        "decode_audio",
        lambda *args: (np.ones((1, 12480), dtype=np.float32), 32000),
    )
    result = _predictor().get_frame_map("unused.wav")
    native_width = 1 / 7.6
    expected = [native_width / 0.25, (0.39 - 2 * native_width) / 0.14]
    np.testing.assert_allclose(result.scores[:, 3], expected, rtol=1e-6)


def test_offset_is_recording_relative_and_shared_duration_controls_shape(
    monkeypatch, backend
):
    monkeypatch.setattr(
        birdcode,
        "decode_audio",
        lambda *args: (np.ones((1, 32000), dtype=np.float32), 32000),
    )
    predictor = _predictor()
    result = predictor.get_frame_map(
        "unused.wav", start_seconds=0.6, recording_duration_sec=1.25
    )
    np.testing.assert_array_equal(
        result.frame_coverage, [False, False, True, True, False]
    )
    # The first eligible bin starts at 0.5 but contributes audio only from 0.6.
    np.testing.assert_allclose(result.scores[2, 3], (1 / 7.6) / 0.15)
    assert result.scores[0, 3] == result.scores[4, 3] == 0

    after_end = predictor.get_frame_map("unused.wav", start_seconds=1.5)
    np.testing.assert_array_equal(after_end.frame_coverage, False)
    assert len(backend.padded_lengths) == 1


@pytest.mark.parametrize(
    "requested,bundled",
    [(["c", "a"], True), (None, True), (["c", "a"], False), (["a", "b", "c"], False)],
)
def test_selected_detector_slices_classifier_and_prototypes_before_construction(
    tmp_path, monkeypatch, requested, bundled
):
    import json
    import torch

    (tmp_path / "checkpoint").mkdir()
    (tmp_path / "config.json").write_text(
        json.dumps(
            {
                "labels": ["a", "b", "c"],
                "encoder": {"type": "audioprotopnet_frame", "num_prototypes": 6},
            }
        )
    )
    (tmp_path / "checkpoint/labels.txt").write_text("a\nb\nc\n")
    (tmp_path / "convnext-config.json").write_text("{}")
    original = {
        "classifier.weight": torch.arange(6).reshape(3, 2).float(),
        "classifier.bias": torch.arange(3).float(),
        "encoder.prototype_vectors": torch.arange(12).reshape(6, 2, 1, 1).float(),
        "encoder.backbone": torch.tensor([42.0]),
    }
    torch.save(original, tmp_path / "checkpoint/best_model.pt")
    selected = [
        label for label in ["a", "b", "c"] if requested is None or label in requested
    ]
    rows = [i for i, label in enumerate(["a", "b", "c"]) if label in selected]
    groups = [j for i in rows for j in (2 * i, 2 * i + 1)]
    calls = []

    class Detector:
        def eval(self):
            return self

        def to(self, device):
            assert device == "cpu"
            return self

        def load_state_dict(self, state, *, strict):
            assert strict
            assert torch.equal(
                state["classifier.weight"], original["classifier.weight"][rows]
            )
            assert torch.equal(
                state["classifier.bias"], original["classifier.bias"][rows]
            )
            assert torch.equal(
                state["encoder.prototype_vectors"],
                original["encoder.prototype_vectors"][groups],
            )
            assert torch.equal(state["encoder.backbone"], original["encoder.backbone"])
            calls.append("loaded")

    def create(config, labels, *, backbone_config_path):
        assert labels == selected
        assert config["labels"] == selected
        assert config["encoder"]["num_prototypes"] == 2 * len(selected)
        assert backbone_config_path == tmp_path / "convnext-config.json"
        calls.append("created")
        return Detector()

    if bundled:
        monkeypatch.setitem(sys.modules, "sound_event_detection.models", None)
        monkeypatch.setitem(
            sys.modules, "sound_event_detection.models.frame_detector", None
        )
    else:
        monkeypatch.setitem(
            sys.modules,
            "sound_event_detection.models",
            SimpleNamespace(FrameDetector=Detector),
        )
        monkeypatch.setitem(
            sys.modules,
            "sound_event_detection.models.frame_detector",
            SimpleNamespace(create_detector_from_config=create),
        )
    detector = birdcode._load_detector(
        tmp_path, "cpu", requested, detector_factory=create if bundled else None
    )
    assert isinstance(detector, Detector)
    assert calls == ["created", "loaded"]
    # Scope selection must not modify the checkpoint on disk.
    reloaded = torch.load(tmp_path / "checkpoint/best_model.pt", weights_only=True)
    assert torch.equal(reloaded["classifier.weight"], original["classifier.weight"])
