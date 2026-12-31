from pathlib import Path

import numpy as np
import pytest
import torch

from britekit import BirdNetPredictor
from britekit.core import birdnet
from britekit.core.exceptions import InferenceError


@pytest.fixture
def model_batches(monkeypatch):
    batches = []

    class Model:
        def eval(self):
            return self

        def __call__(self, batch):
            batches.append(batch.clone().numpy())
            initial = batch[:, 0]
            return torch.stack((initial, 1 - initial), dim=1), None

    def load(checkpoint, *, map_location):
        assert checkpoint == "preview.pt" and map_location == torch.device("cpu")
        return Model()

    monkeypatch.setattr(birdnet.torch.jit, "load", load)
    return batches


def test_birdnet_projects_batched_segments_and_clips_padding(
    model_batches, monkeypatch
):
    predictor = BirdNetPredictor(
        Path("preview.pt"),
        ["second", "missing", "first"],
        {"first": 0, "second": 1},
        label_count=2,
        batch_size=2,
    )
    rate = 32_000
    audio = np.concatenate((np.full(3 * rate, 0.25), np.full(rate // 2, 0.75)))

    def unexpected_decode(_):
        pytest.fail("The caller supplied decoded audio")

    monkeypatch.setattr(birdnet, "decode_audio", unexpected_decode)
    result = predictor.get_frame_map(
        "unused.wav", decoded_audio=(audio[None], rate), recording_duration_sec=4
    )

    assert result.duration_seconds == len(audio) / rate
    assert len(model_batches) == 1
    batch = model_batches[0]
    assert batch.shape == (2, 3 * rate)
    np.testing.assert_array_equal(batch[1, : rate // 2], 0.75)
    np.testing.assert_array_equal(batch[1, rate // 2 :], 0.0)
    np.testing.assert_array_equal(result.class_coverage, [True, False, True])
    np.testing.assert_array_equal(result.frame_coverage, [True] * 14 + [False] * 2)
    np.testing.assert_array_equal(
        result.scores,
        [[0.75, 0, 0.25]] * 12 + [[0.25, 0, 0.75]] * 2 + [[0, 0, 0]] * 2,
    )


def test_birdnet_crop_resamples_stereo_and_weights_boundary(model_batches, monkeypatch):
    predictor = BirdNetPredictor("preview.pt", ["first"], {"first": 0}, label_count=2)
    rate = 16_000
    mono = np.concatenate((np.full(13 * rate // 4, 0.125), np.full(rate // 2, 0.625)))
    monkeypatch.setattr(
        birdnet,
        "decode_audio",
        lambda _: (np.stack((mono - 0.125, mono + 0.125)), rate),
    )

    def resample(audio, *, orig_sr, target_sr, res_type):
        assert (orig_sr, target_sr, res_type) == (rate, 2 * rate, "soxr_hq")
        np.testing.assert_array_equal(audio, mono)
        return np.repeat(audio, 2)

    monkeypatch.setattr(birdnet.librosa, "resample", resample)
    result = predictor.get_frame_map("recording.wav", start_seconds=0.3125)

    assert len(model_batches) == 2
    np.testing.assert_array_equal(result.frame_coverage, [False] + [True] * 14)
    # The boundary at 3.3125 falls a quarter of the way through row 13.
    np.testing.assert_allclose(result.scores[:, 0], [0] + [0.125] * 12 + [0.5, 0.625])


def test_birdnet_averages_overlapping_windows_without_covering_padding(model_batches):
    predictor = BirdNetPredictor(
        "preview.pt",
        ["first"],
        {"first": 0},
        label_count=2,
        batch_size=2,
        overlap_seconds=1.5,
    )
    rate = 32_000
    hop = 48_000
    audio = np.full(4 * rate, 0.75, dtype=np.float32)
    audio[:hop] = 0.25
    result = predictor.get_frame_map(
        "unused.wav",
        decoded_audio=(audio[None], rate),
        recording_duration_sec=5,
    )

    assert len(model_batches) == 1
    batch = model_batches[0]
    assert batch.shape == (2, 3 * rate)
    np.testing.assert_array_equal(batch[0], audio[: 3 * rate])
    np.testing.assert_array_equal(batch[1, : len(audio) - hop], audio[hop:])
    np.testing.assert_array_equal(batch[1, len(audio) - hop :], 0.0)
    np.testing.assert_array_equal(result.frame_coverage, [True] * 16 + [False] * 4)
    np.testing.assert_array_equal(
        result.scores[:, 0], [0.25] * 6 + [0.5] * 6 + [0.75] * 4 + [0] * 4
    )


def test_birdnet_short_recording_and_checkpoint_width(model_batches):
    predictor = BirdNetPredictor("preview.pt", ["first"], {"first": 0}, label_count=3)
    result = predictor.get_frame_map(
        "unused.wav", decoded_audio=(np.zeros((1, 4000), dtype=np.float32), 32_000)
    )
    assert result.scores.shape == (0, 1)
    assert not model_batches
    with pytest.raises(InferenceError, match="Unexpected BirdNET output shape"):
        predictor.get_frame_map(
            "unused.wav", decoded_audio=(np.zeros((1, 4001), dtype=np.float32), 32_000)
        )


def test_logit_overlap_preserves_single_windows_and_padding(model_batches):
    predictor = BirdNetPredictor(
        "preview.pt",
        ["first"],
        {"first": 0},
        label_count=2,
        overlap_seconds=1,
        overlap_pooling="logit",
    )
    audio = np.full((1, 5 * 32000), 0.8, dtype=np.float32)
    audio[0, : 2 * 32000] = 0.5
    result = predictor.get_frame_map(
        "unused.wav", decoded_audio=(audio, 32000), recording_duration_sec=6
    )
    # The geometric mean of odds 1 and 4 is 2, or probability 2/3.
    np.testing.assert_allclose(
        result.scores[:, 0], [0.5] * 8 + [2 / 3] * 4 + [0.8] * 8 + [0] * 4
    )
    np.testing.assert_array_equal(result.frame_coverage, [True] * 20 + [False] * 4)


def test_logit_pooling_weights_partial_bins_and_handles_extremes():
    scores, mask = birdnet.pool_frames(
        np.array([[0.0, 0.5], [1.0, 0.8]], dtype=np.float32),
        1 / 2.25,
        2,
        8,
        0,
        0.0,
        3.25,
        window_duration=3.0,
        logit_pooling=True,
    )
    # From 2 to 2.5 s the first window contributes twice as much real audio.
    odds = 4 ** (1 / 3)
    assert scores[4, 1] == pytest.approx(odds / (1 + odds))
    assert scores[5, 0] == pytest.approx(0.5)
    np.testing.assert_array_equal(scores[[0, 6, 7], 0], [0, 1, 0])
    assert np.isfinite(scores).all()
    assert mask.tolist() == [True] * 7 + [False]


def test_reject_unknown_overlap_pooling():
    with pytest.raises(ValueError, match="overlap_pooling"):
        BirdNetPredictor(
            "unused.pt", ["first"], {"first": 0}, label_count=2, overlap_pooling="other"
        )


def test_logit_pooling_spans_frame_blocks():
    # At 4 Hz, frame 4096 starts an overlap with an input from the previous block.
    native = np.full((513, 1), 0.5, dtype=np.float32)
    native[-1] = 0.8
    scores, coverage = birdnet.pool_frames(
        native, 0.5, 4, 4108, 0, 0.0, 1027.0, window_duration=3.0, logit_pooling=True
    )
    assert coverage.all()
    np.testing.assert_allclose(scores[4095:, 0], [0.5] + [2 / 3] * 4 + [0.8] * 8)
