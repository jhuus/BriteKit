import numpy as np
import pytest

from britekit.core.base_config import BaseConfig
from britekit.core.score_labeler import ScoreLabeler


@pytest.mark.parametrize(
    "options, temperature", [({}, 0.015), ({"temperature": 0.1}, 0.1)]
)
def test_fixed_segment_temperature_and_partial_segment(options, temperature):
    cfg = BaseConfig()
    cfg.train.sed_fps = 2
    cfg.infer.segment_len = 1
    cfg.infer.min_score = 0
    cfg.infer.label_field = "names"
    labeler = ScoreLabeler(cfg, ["bird"], ["B"], [], [], **options)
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
