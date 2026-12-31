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
    assert [(x.start_time, x.end_time) for x in labels["b"]] == [(0, 1), (1, 1.5)]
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


def timing_labeler(length):
    cfg = BaseConfig()
    cfg.train.sed_fps = 4
    cfg.infer.segment_len = length
    cfg.infer.min_score = 0.7
    cfg.infer.label_field = "names"
    return ScoreLabeler(cfg, ["bird"], ["B"], [], [])


@pytest.mark.parametrize("length", [0.5, 0.6, 0.7, 1.0, 3.0])
def test_window_containing_late_call_does_not_drift(length):
    frames = np.zeros((14420, 1))
    frames[14402] = 1
    labels = timing_labeler(length).get_frame_labels(frames)["bird"]
    assert len(labels) == 1
    hit = labels[0]
    assert hit.start_time <= 14402.5 / 4 <= hit.end_time
    assert hit.end_time - hit.start_time == pytest.approx(length)


@pytest.mark.parametrize("length", [None, 0.6, 3.0])
def test_decoded_duration_limits_labels_and_cached_dataframe(length):
    scorer = timing_labeler(length)
    frames = np.ones((42, 1))
    for duration in (10.40254, 10.32, 9.0, 0.0):
        labels = scorer.get_frame_labels(frames, recording_duration=duration)["bird"]
        assert all(0 <= x.start_time < x.end_time <= duration for x in labels)
        df = scorer.get_dataframe(None, frames, [], "clip", recording_duration=duration)
        assert df["end_time"].tolist() == [x.end_time for x in labels]
        if duration:
            assert labels[-1].end_time == duration
        else:
            assert not labels


def test_segment_model_omits_padding_and_clips_last_spectrogram():
    scorer = timing_labeler(None)
    scorer.cfg.audio.spec_duration = 3
    labels = scorer.get_segment_labels(
        np.ones((3, 1)), [0, 3, 6], recording_duration=3.75
    )["bird"]
    assert [(x.start_time, x.end_time) for x in labels] == [(0, 3), (3, 3.75)]


def test_fractional_windows_pool_each_frame_once_and_keep_the_partial_tail():
    scorer = timing_labeler(0.6)
    scorer.cfg.infer.min_score = 0.0
    frames = np.arange(10, dtype=float)[:, None] / 10
    # At 4 fps, 0.6-second windows have edges 0, 2, 5, 7, 10.
    hits = scorer.get_frame_labels(frames, recording_duration=2.4)["bird"]
    assert [x.score for x in hits] == pytest.approx([0.075, 0.375, 0.575, 0.875])
    assert [x.start_time for x in hits] == pytest.approx([0, 0.6, 1.2, 1.8])
    assert hits[-1].end_time == 2.4


def test_padding_does_not_raise_the_score_of_a_short_last_window():
    frames = np.array([[0.25], [0.25], [1.0], [1.0]])
    assert not timing_labeler(1).get_frame_labels(frames, recording_duration=0.5)[
        "bird"
    ]


def test_analyzer_exports_keep_the_decoded_boundary(tmp_path, monkeypatch):
    import csv
    from types import SimpleNamespace

    from britekit.core import analyzer

    scorer = timing_labeler(3.0)
    predictor = SimpleNamespace(
        audio=SimpleNamespace(source_duration=10.40259),
        get_recording_scores=lambda *_: (None, np.ones((42, 1)), []),
        save_manifest=lambda path: None,
        get_class_name=lambda name: name,
        get_frame_labels=scorer.get_frame_labels,
        get_dataframe=scorer.get_dataframe,
    )
    scorer.cfg.infer.initial_offsets = None
    scorer.cfg.infer.num_threads = 1
    scorer.cfg.misc.exclude_list = None
    monkeypatch.setattr(analyzer, "get_config", lambda: scorer.cfg)
    monkeypatch.setattr(analyzer, "Predictor", lambda *args, **kwargs: predictor)
    recording = tmp_path / "clip.wav"
    recording.touch()
    analyzer.Analyzer().run(str(recording), str(tmp_path), rtype="both")
    with (tmp_path / "scores.csv").open() as stream:
        rows = list(csv.DictReader(stream))
    labels = (tmp_path / "clip_scores.txt").read_text().splitlines()
    assert len(rows) == len(labels) == 4
    assert float(rows[-1]["end_time"]) == 10.40259
    assert float(labels[-1].split()[1]) == 10.40259
