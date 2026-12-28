import numpy as np
import pytest

from britekit.core.base_config import BaseConfig
from britekit.core.score_labeler import ScoreLabeler


def test_fixed_windows_pool_top_two_per_class_before_thresholding():
    cfg = BaseConfig()
    cfg.train.sed_fps = 4
    cfg.infer.segment_len = 1
    cfg.infer.min_score = 0.75
    cfg.infer.label_field = "names"
    labeler = ScoreLabeler(cfg, ["a", "b"], ["A", "B"], [], [])
    frames = np.array(
        [[0.5, 0.1], [0.1, 0.8], [0.0, 0.8], [1.0, 0.2], [0.0, 0.75], [0.9, 0.75]]
    )
    original = frames.copy()
    labels = labeler.get_frame_labels(frames)
    assert [x.score for x in labels["a"]] == pytest.approx([0.875])
    assert [x.score for x in labels["b"]] == pytest.approx([0.8, 0.75])
    assert [(x.start_time, x.end_time) for x in labels["b"]] == [(0, 1), (1, 2)]
    np.testing.assert_array_equal(frames, original)


@pytest.mark.parametrize("fps", [1, 4])
def test_single_frame_keeps_its_score(fps):
    cfg = BaseConfig()
    cfg.train.sed_fps = fps
    cfg.infer.segment_len = 1
    cfg.infer.min_score = 0.7
    cfg.infer.label_field = "names"
    labeler = ScoreLabeler(cfg, ["bird"], ["B"], [], [])
    labels = labeler.get_frame_labels(np.array([[0.8]]))
    assert [x.score for x in labels["bird"]] == pytest.approx([0.8])


@pytest.mark.parametrize("temperature", [0.015, 0.1])
def test_fixed_segment_temperature_and_partial_segment(temperature):
    cfg = BaseConfig()
    cfg.train.sed_fps = 2
    cfg.infer.segment_len = 1
    cfg.infer.min_score = 0
    cfg.infer.label_field = "names"
    labeler = ScoreLabeler(cfg, ["bird"], ["B"], [], [], temperature=temperature)
    frames = np.array([[0.2], [0.8], [0.4], [-1], [-1], [-1], [0.6]])
    labels = labeler.get_frame_labels(frames)["bird"]
    expected = temperature * np.log(
        np.exp(frames[:4].reshape(2, 2) / temperature).mean(axis=1)
    )
    np.testing.assert_allclose(
        [label.score for label in labels], [*expected, 0.6], atol=1e-6
    )


@pytest.mark.parametrize("temperature", [0, -1, np.inf, np.nan])
def test_invalid_temperature(temperature):
    with pytest.raises(ValueError, match="temperature"):
        ScoreLabeler(BaseConfig(), [], [], [], [], temperature=temperature)
