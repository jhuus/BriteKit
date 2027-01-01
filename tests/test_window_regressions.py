"""Regression tests for window timing, score pooling and inference exports."""

from pathlib import Path
from types import SimpleNamespace

from click.testing import CliRunner
import numpy as np
import pytest
import yaml

from britekit.commands import _analyze, _ensemble
from britekit.core import analyzer, util
from britekit.core.base_config import BaseConfig
from britekit.core.exceptions import InferenceError
from britekit.core.frame_grid import frame_count
from britekit.core.score_labeler import ScoreLabeler
from britekit.testing.base_tester import BaseTester
from britekit.testing.iou_tester import IoUTester
from britekit.testing.per_segment_tester import PerSegmentTester


def make_labeler(length, fps=4):
    cfg = BaseConfig()
    cfg.audio.spec_duration = 3.0
    cfg.train.sed_fps = fps
    cfg.infer.segment_len = length
    cfg.infer.min_score = 0.7
    cfg.infer.label_field = "names"
    cfg.infer.initial_offsets = None
    cfg.misc.exclude_list = None
    return ScoreLabeler(cfg, ["bird"], ["B"], [], [])


def export(tmp_path, monkeypatch, length, duration, mode, *, fps=4, files=1):
    """Simulate a model that returns one positive class throughout a clip."""
    cfg = make_labeler(length, fps).cfg
    cfg.infer.min_score = 0.0
    cfg.infer.num_threads = files
    wav_dir = tmp_path / "recordings"
    wav_dir.mkdir(exist_ok=True)
    for index in range(files):
        (wav_dir / f"clip{index}.wav").touch()

    def fake_predictor(*args, **kwargs):
        labeler = ScoreLabeler(cfg, ["bird"], ["B"], [], [])

        def predict(*args):
            if length is None:
                return np.ones((2, 1)), None, [0.0, 3.0]
            count = frame_count(duration, fps)
            return None, np.ones((count, 1), dtype=np.float32), []

        def manifest(folder):
            data = {
                "audio": {"spec_duration": cfg.audio.spec_duration},
                "inference": {"segment_len": length, "overlap": 0.0, "min_score": 0.0},
            }
            (Path(folder) / "manifest.yaml").write_text(yaml.safe_dump(data))

        return SimpleNamespace(
            audio=SimpleNamespace(source_duration=duration),
            get_recording_scores=predict,
            get_class_name=lambda name: name,
            save_manifest=manifest,
            get_segment_labels=labeler.get_segment_labels,
            get_frame_labels=labeler.get_frame_labels,
            get_dataframe=labeler.get_dataframe,
        )

    monkeypatch.setattr(analyzer, "get_config", lambda: cfg)
    monkeypatch.setattr(analyzer, "Predictor", fake_predictor)
    output = tmp_path / mode
    analyzer.Analyzer().run(str(wav_dir), str(output), rtype=mode)
    return str(output)


@pytest.mark.parametrize("mode", ["csv", "audacity"])
@pytest.mark.parametrize("length", [3.0, None], ids=["frame", "segment"])
def test_report_reader_accepts_a_clipped_final_window(
    tmp_path, monkeypatch, mode, length
):
    folder = export(tmp_path, monkeypatch, length, 5.5, mode)
    df = util.inference_output_to_dataframe(folder)
    assert df["start_time"].tolist() == [0.0, 3.0]
    assert df["end_time"].tolist() == [3.0, 5.5]
    tester = BaseTester()
    tester.get_labels(folder)
    assert tester.segment_len == 3.0
    assert tester.overlap == 0.0
    assert sorted(tester.labels_by_segment["clip0"]) == [0, 1]


@pytest.mark.parametrize(
    "length,duration,expected_length,rows",
    [
        (None, 1.0, 3.0, 1),
        (2.0, 0.75, 2.0, 1),
        (3.0, 3.5, 3.0, 2),
        (0.6, 2.4, 0.6, 4),
        (0.6, 2.41, 0.6, 4),  # Last 10 ms round to the existing frame grid.
    ],
)
def test_report_scores_every_exported_window(
    tmp_path, monkeypatch, length, duration, expected_length, rows
):
    folder = export(tmp_path, monkeypatch, length, duration, "csv")
    annotations = tmp_path / "annotations.csv"
    annotations.write_text(
        "recording,class,start_time,end_time\n"
        f"clip0,bird,{duration - 0.4},{duration}\n"
    )
    tester = PerSegmentTester(
        str(annotations),
        str(tmp_path),
        folder,
        str(tmp_path / "report"),
        0.7,
        save_matrices=False,
    )
    tester.cfg = BaseConfig()
    tester.recording_duration = {"clip0": duration}
    monkeypatch.setattr(tester, "get_recording_info", lambda: None)
    tester.initialize()
    assert tester.segment_len == expected_length
    assert tester.overlap == 0.0
    assert tester.segments_per_recording["clip0"] == list(range(rows))
    assert tester.y_true_annotated[:, 0].tolist() == [0] * (rows - 1) + [1]
    assert tester.y_pred_annotated[:, 0].tolist() == [1] * rows
    metadata = tester.label_df[["recording", "name", "start_time", "end_time"]]
    source, target = _ensemble._build_prediction_mapping(tester, metadata)
    np.testing.assert_array_equal(source, np.arange(rows))
    np.testing.assert_array_equal(target, np.arange(rows))


def test_reader_uses_full_width_even_if_a_short_clip_sorts_first(tmp_path):
    (tmp_path / "scores.csv").write_text(
        "recording,name,start_time,end_time,score\n"
        "a,bird,0,0.75,0.8\n"
        "b,bird,0,3,0.8\n"
        "b,bird,1,4,0.8\n"
        "b,bird,2,4.5,0.8\n"
        "b,bird,3,4.5,0.8\n"
    )
    tester = BaseTester()
    tester.get_labels(str(tmp_path), trim_overlap=False)
    assert tester.segment_len == 3.0
    assert tester.overlap == 2.0
    assert sorted(tester.labels_by_segment["b"]) == [0, 1, 2, 3]
    assert tester.labels_by_segment["b"][3][0].end == 4.5


def test_fractional_window_indices_stay_aligned_an_hour_later(tmp_path):
    (tmp_path / "scores.csv").write_text(
        "recording,name,start_time,end_time,score\n"
        "clip,bird,0,0.6,0.8\n"
        "clip,bird,3600,3600.6,0.8\n"
        "clip,bird,3600.6,3601.2,0.8\n"
        "clip,bird,3601.2,3601.4,0.8\n"
    )
    tester = BaseTester()
    tester.get_labels(str(tmp_path))
    assert tester.segment_len == 0.6
    assert tester.overlap == 0.0
    assert sorted(tester.labels_by_segment["clip"]) == [0, 6000, 6001, 6002]


def test_sparse_labels_keep_unscored_segments_in_the_report(tmp_path):
    (tmp_path / "scores.csv").write_text(
        "recording,name,start_time,end_time,score\n"
        "clip,bird,0,3,0.8\n"
        "clip,bird,6,9,0.8\n"
    )
    tester = PerSegmentTester("unused", "unused", str(tmp_path), "", 0.7)
    tester.get_labels(str(tmp_path))
    tester.recording_duration = {"clip": 12.0}
    tester.annotations = {"clip": []}
    tester.init_y_true()
    assert tester.overlap == 0
    assert sorted(tester.labels_by_segment["clip"]) == [0, 2]
    assert tester.segments_per_recording["clip"] == [0, 1, 2, 3]


@pytest.mark.parametrize("end", [3, 4, 7])
def test_reader_still_rejects_invalid_or_inconsistent_windows(tmp_path, end):
    (tmp_path / "scores.csv").write_text(
        "recording,name,start_time,end_time,score\n"
        "clip,bird,0,3,0.8\n"
        f"clip,bird,3,{end},0.8\n"
        "clip,bird,6,9,0.8\n"
    )
    with pytest.raises(SystemExit):
        BaseTester().get_labels(str(tmp_path))


def test_audacity_and_csv_yield_the_same_iou(tmp_path, monkeypatch):
    annotations = {"clip0": {"bird": [(0.0, 1.5)]}}
    scores = {}
    for mode in ("csv", "audacity"):
        folder = export(tmp_path, monkeypatch, 0.6, 2.4, mode)
        tester = IoUTester("unused", folder, str(tmp_path))
        labels = tester._load_labels()
        scores[mode] = tester._compute_iou(annotations, labels, 0.7)
    assert scores["csv"] == pytest.approx(1.5 / 2.4)
    assert scores["audacity"] == pytest.approx(scores["csv"])


def test_audacity_keeps_positive_duration_for_a_short_tail(tmp_path, monkeypatch):
    folder = export(tmp_path, monkeypatch, 0.687, 0.688, "audacity", fps=8)
    labels = util.labels_to_list(folder)
    assert len(labels) == 2
    assert labels[-1].start_time == labels[0].end_time == 0.687
    assert labels[-1].start_time < labels[-1].end_time <= 0.688


def test_half_frame_tie_does_not_drop_the_last_detection():
    # 15 windows end at exactly 10.5 s. The recording grid rounds 31.5 to 32.
    labeler = make_labeler(0.7, fps=3)
    frames = np.zeros((frame_count(10.5, 3), 1), dtype=np.float32)
    frames[-1] = 1.0
    hits = labeler.get_frame_labels(frames, recording_duration=10.5)["bird"]
    assert len(hits) == 1
    assert (hits[0].start_time, hits[0].end_time) == pytest.approx((9.8, 10.5))
    assert hits[0].score == pytest.approx(0.75)


@pytest.mark.parametrize("fps,seconds,expected", [(15, 4.1, 62), (25, 2.18, 54)])
def test_frame_count_rounds_exact_ties_to_even(fps, seconds, expected):
    assert frame_count(seconds, fps) == expected
    assert frame_count(seconds - 1 / 32000, fps) == int(seconds * fps)
    assert frame_count(seconds + 1 / 32000, fps) == int(seconds * fps) + 1


@pytest.mark.parametrize("length", [None, 1.0], ids=["variable", "fixed"])
def test_exact_end_excludes_the_first_padding_frame(length):
    labeler = make_labeler(length, fps=25)
    # Row 28 starts exactly at the end of the 1.12-second recording.
    frames = np.zeros((29, 1), dtype=np.float32)
    frames[28] = 1.0
    assert not labeler.get_frame_labels(frames, recording_duration=1.12)["bird"]
    duration = 1.12 + 1 / 32000
    hits = labeler.get_frame_labels(frames, recording_duration=duration)["bird"]
    assert len(hits) == 1
    assert hits[0].start_time < hits[0].end_time == duration


@pytest.mark.parametrize("dtype", [np.int64, np.bool_])
def test_one_frame_first_window_preserves_later_fractional_scores(dtype):
    labeler = make_labeler(0.3)
    frames = np.array([0, 0, 0, 1, 0, 0], dtype=dtype)[:, None]
    hits = labeler.get_frame_labels(frames, recording_duration=1.5)["bird"]
    assert [hit.score for hit in hits] == pytest.approx([0.75])


@pytest.mark.parametrize("files", [1, 2])
def test_subframe_length_fails_the_batch(tmp_path, monkeypatch, files):
    with pytest.raises(InferenceError, match="at least one frame"):
        export(tmp_path, monkeypatch, 0.2, 1.0, "csv", files=files)
    assert not (tmp_path / "csv" / "scores.csv").exists()


def test_cli_reports_inference_failure(tmp_path, monkeypatch):
    def fail(*args, **kwargs):
        raise InferenceError("A fixed segment must span at least one frame.")

    cfg = BaseConfig()
    cfg.misc.exclude_list = None
    monkeypatch.setattr(_analyze, "get_config", lambda *_: cfg)
    monkeypatch.setattr(analyzer, "get_config", lambda: cfg)
    monkeypatch.setattr(analyzer.Analyzer, "run", fail)
    monkeypatch.setattr(util, "get_device", lambda: "cpu")
    monkeypatch.setattr(util, "set_logging", lambda **kwargs: None)
    result = CliRunner().invoke(_analyze._analyze_cmd, [str(tmp_path), "--seg", "0.2"])
    assert result.exit_code == 1
    assert "at least one frame" in result.output
