#!/usr/bin/env python3

from pathlib import Path
from unittest.mock import MagicMock

from click.testing import CliRunner
import numpy as np
import pandas as pd
import pytest

from britekit.commands import _reports
from britekit.testing.base_tester import BaseTester, Label
from britekit.testing.per_segment_tester import Annotation, PerSegmentTester


def make_tester() -> PerSegmentTester:
    tester = PerSegmentTester.__new__(PerSegmentTester)
    BaseTester.__init__(tester)
    tester.segment_len = 3.0
    tester.overlap = 0.0
    tester.trained_classes = ["A", "B", "C"]
    tester.trained_class_set = set(tester.trained_classes)
    tester.annotated_classes = ["A", "C"]
    tester.annotated_class_set = set(tester.annotated_classes)
    tester.set_class_indexes()
    return tester


def test_init_y_true_builds_expected_numpy_backed_dataframes():
    tester = make_tester()
    tester.recording_duration = {"rec": 9.0}
    tester.annotations = {"rec": [Annotation(0.5, 1.0, "A"), Annotation(3.2, 3.8, "C")]}

    tester.init_y_true()

    expected = pd.DataFrame(
        {
            "": ["rec-0", "rec-1", "rec-2"],
            "A": np.array([1, 0, 0], dtype=np.uint8),
            "B": np.array([0, 0, 0], dtype=np.uint8),
            "C": np.array([0, 1, 0], dtype=np.uint8),
        }
    )
    pd.testing.assert_frame_equal(tester.y_true_trained_df, expected)
    assert tester.y_true_annotated_df.columns.tolist() == ["", "A", "C"]
    assert tester.segments_per_recording == {"rec": [0, 1, 2]}


def test_init_y_pred_populates_scores_and_preserves_duplicate_behavior():
    tester = make_tester()
    tester.segments_per_recording = {"rec": [0, 1]}
    first = Label("rec", "A", 0.0, 3.0, 0.8)
    second = Label("rec", "A", 0.0, 3.0, 0.3)
    third = Label("rec", "C", 3.0, 6.0, 0.7)
    first.segment = second.segment = 0
    third.segment = 1
    tester.labels_per_recording = {"rec": [first, second, third]}

    tester.init_y_pred(tester.segments_per_recording, use_max_score=False)
    assert tester.y_pred_trained_df["A"].tolist() == pytest.approx([0.3, 0.0])
    assert tester.y_pred_trained_df["C"].tolist() == pytest.approx([0.0, 0.7])
    assert tester.y_pred_annotated_df.columns.tolist() == ["", "A", "C"]

    tester.init_y_pred(tester.segments_per_recording, use_max_score=True)
    assert tester.y_pred_trained_df["A"].tolist() == pytest.approx([0.8, 0.0])


class NoIterationList(list):
    def __iter__(self):
        raise AssertionError("full recording label list was scanned")


def test_precision_in_seconds_uses_segment_label_index():
    tester = make_tester()
    tester.segments_per_recording = {"rec": [0, 1]}
    label = Label("rec", "A", 0.0, 3.0, 0.9)
    label.segment = 0
    tester.labels_per_recording = {"rec": NoIterationList([label])}
    tester.labels_by_segment = {"rec": {0: [label], 1: []}}
    tester.y_true_annotated = np.array([[1, 0], [0, 0]], dtype=np.float32)

    precision, tp_secs, fp_secs, _, _ = tester._calc_precision_in_seconds(0.5)

    assert precision == 1.0
    assert tp_secs == 3.0
    assert fp_secs == 0.0


@pytest.mark.parametrize(
    ("metric", "stats_method", "stats_key"),
    [
        ("macro_pr", "get_pr_auc_stats", "macro_pr_auc"),
        ("micro_pr", "get_pr_auc_stats", "micro_pr_auc_trained"),
        ("macro_roc", "get_roc_auc_stats", "macro_roc_auc"),
        ("micro_roc", "get_roc_auc_stats", "micro_roc_auc_trained"),
    ],
)
def test_get_auc_metric_matches_full_statistics(
    metric: str, stats_method: str, stats_key: str
):
    tester = make_tester()
    tester.y_true_trained = np.array(
        [[1, 0, 0], [0, 1, 0], [0, 0, 1], [1, 0, 1]], dtype=np.float32
    )
    tester.y_pred_trained = np.array(
        [
            [0.9, 0.2, 0.1],
            [0.3, 0.8, 0.2],
            [0.2, 0.1, 0.7],
            [0.8, 0.3, 0.6],
        ],
        dtype=np.float32,
    )
    tester.y_true_annotated = tester.y_true_trained[:, [0, 2]]
    tester.y_pred_annotated = tester.y_pred_trained[:, [0, 2]]

    expected = getattr(tester, stats_method)()[stats_key]

    assert tester.get_auc_metric(metric) == pytest.approx(expected)


@pytest.mark.parametrize("save_matrices", [True, False])
def test_initialize_can_skip_matrix_csvs(
    tmp_path: Path, save_matrices: bool, monkeypatch: pytest.MonkeyPatch
):
    tester = make_tester()
    tester.output_dir = str(tmp_path)
    tester.label_dir = "unused"
    tester.recording_dir = "unused"
    tester.save_matrices = save_matrices
    tester.segments_per_recording = {"rec": [0]}
    monkeypatch.setattr(tester, "get_labels", MagicMock())
    monkeypatch.setattr(tester, "get_recording_info", MagicMock())
    monkeypatch.setattr(tester, "get_annotations", MagicMock())
    monkeypatch.setattr(tester, "init_y_true", MagicMock())
    monkeypatch.setattr(tester, "init_y_pred", MagicMock())
    monkeypatch.setattr(tester, "convert_to_numpy", MagicMock())
    monkeypatch.setattr(tester, "check_if_arrays_match", MagicMock())
    matrix = pd.DataFrame({"": ["rec-0"], "A": [1]})
    tester.y_true_annotated_df = matrix
    tester.y_pred_annotated_df = matrix
    tester.y_true_trained_df = matrix
    tester.y_pred_trained_df = matrix

    tester.initialize()

    expected_files = {
        "y_true_annotated.csv",
        "y_pred_annotated.csv",
        "y_true_trained.csv",
        "y_pred_trained.csv",
    }
    written_files = {path.name for path in tmp_path.iterdir()}
    assert written_files == (expected_files if save_matrices else set())


def test_rpt_test_forwards_skip_matrices(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
):
    labels_path = tmp_path / "labels"
    labels_path.mkdir()
    tester_class = MagicMock()
    cfg = MagicMock()
    cfg.infer.min_score = 0.2
    monkeypatch.setattr(_reports, "get_config", MagicMock(return_value=cfg))
    monkeypatch.setattr(
        "britekit.testing.per_segment_tester.PerSegmentTester", tester_class
    )

    _reports.rpt_test(
        granularity="segment",
        annotations_path=str(tmp_path / "annotations.csv"),
        label_dir="labels",
        output_path=str(tmp_path / "output"),
        recordings_path=str(tmp_path),
        save_matrices=False,
    )

    tester_class.assert_called_once_with(
        str(tmp_path / "annotations.csv"),
        str(tmp_path),
        str(labels_path),
        str(tmp_path / "output"),
        0.2,
        save_matrices=False,
        min_segments=None,
    )
    tester_class.return_value.run.assert_called_once_with()


def test_pw_auc_weights_precision_before_averaging_and_groups_ties():
    tester = make_tester()
    tester.y_true_trained = np.array([[1, 0, 0], [0, 0, 1]])
    tester.y_pred_trained = np.array([[0.9, 0.95, 0.7], [0.1, 0.2, 0.7]])
    tester.y_true_annotated = tester.y_true_trained[:, [0, 2]]
    tester.y_pred_annotated = tester.y_pred_trained[:, [0, 2]]

    # A has precision 1, C has a tie at precision 1/2. Including B's
    # false positive, both micro recall steps have precision 1/2.
    assert tester.get_pw_auc_stats() == pytest.approx({2: 0.4375, 3: 0.34375})
    assert tester._pw_auc_summary() == ["PW-AUC(2) = 0.4375\n", "PW-AUC(3) = 0.3438\n"]


def test_pw_auc_min_segments_filters_only_macro_at_five_positives():
    tester = make_tester()
    tester.y_true_trained = np.array([[1, 0, 1]] * 4 + [[1, 0, 0]])
    tester.y_pred_trained = np.full((5, 3), 0.5)
    tester.y_true_annotated = tester.y_true_trained[:, [0, 2]]
    tester.y_pred_annotated = tester.y_pred_trained[:, [0, 2]]

    # Only A qualifies for macro. Micro still counts all 9 positives in 15 ties.
    expected = {gamma: (1 + (9 / 15) ** gamma) / 2 for gamma in (2, 3)}
    assert tester.get_pw_auc_stats(min_positives=5) == pytest.approx(expected)
    assert tester._pw_auc_summary(min_positives=5) == [
        "PW-AUC(2) = 0.6800\n",
        "PW-AUC(3) = 0.6080\n",
    ]
    with pytest.raises(ValueError, match="at least 6 positive segments"):
        tester.get_pw_auc_stats(min_positives=6)


def test_pw_auc_uses_recall_increments_for_a_single_class():
    tester = make_tester()
    tester.y_true_trained = tester.y_true_annotated = np.array([[1], [0], [1]])
    tester.y_pred_trained = tester.y_pred_annotated = np.array([[0.9], [0.8], [0.7]])
    assert tester.get_pw_auc_stats() == pytest.approx(
        {gamma: (1 + (2 / 3) ** gamma) / 2 for gamma in (2, 3)}
    )


def test_combined_pr_aligns_ties_and_unannotated_scores(tmp_path):
    tester = make_tester()
    tester.output_dir = str(tmp_path)
    tester.y_true_trained = np.array([[1, 0, 0], [0, 0, 1]])
    tester.y_pred_trained = np.array(
        [[0.9, 0.95, 0.7], [0.1, 0.8, 0.7]], dtype=np.float32
    )
    tester.y_true_annotated = tester.y_true_trained[:, [0, 2]]
    tester.y_pred_annotated = tester.y_pred_trained[:, [0, 2]]
    curves = tester.get_pr_table()
    trained_curve = (
        curves["trained_precisions"],
        curves["trained_recalls"],
        curves["trained_thresholds"],
    )
    pd.testing.assert_frame_equal(
        tester._combined_pr_table(trained_curve), tester._combined_pr_table()
    )
    lines = tester._output_combined_pr(trained_curve)
    assert all("not reached" in line for line in lines[1:])
    assert (tmp_path / "pr_per_threshold_combined.png").stat().st_size > 0
    table = pd.read_csv(tmp_path / "pr_per_threshold_combined.csv").set_index(
        "threshold"
    )
    assert table.index.tolist() == pytest.approx([0.1, 0.7, 0.8, 0.9, 0.95])
    assert table.num_annotated_classes_predicted.tolist() == [2, 2, 1, 1, 0]
    # Both tied C scores count. B contributes only to micro precision.
    assert table.loc[0.7, "precision_macro_annotated"] == 0.75
    assert table.loc[0.7, "precision_micro_trained"] == 0.4
    assert table.loc[0.7, "precision_combined"] == pytest.approx(0.575)
    assert table.loc[0.7, "recall_combined"] == 1
    # C has no predictions, so it contributes only to the recall denominator.
    assert table.loc[0.8, "precision_combined"] == pytest.approx((1 + 1 / 3) / 2)
    assert table.loc[0.8, "recall_macro_annotated"] == 0.5
    assert np.isnan(table.loc[0.95, "precision_combined"])
    assert table.loc[0.95, "recall_combined"] == 0


def test_combined_pr_summary_uses_first_exact_crossing_and_reports_coverage():
    tester = make_tester()
    tester.y_true_annotated = np.array([[1, 1]])
    table = pd.DataFrame(
        {
            "threshold": np.array([0.1, 0.2, 0.3, 0.4], dtype=np.float32),
            "precision_combined": [0.84999, 0.85, 0.82, 0.91],
            "recall_combined": [1, 0.75, 0.5, 0.25],
            "num_annotated_classes_predicted": [2, 2, 2, 1],
        }
    )
    lines = tester._combined_pr_summary(table)
    assert [line.strip() for line in lines if "Threshold" in line] == [
        "Threshold = 0.1",
        "Threshold = 0.2",
        "Threshold = 0.4",
    ]
    assert lines[6:11] == [
        "   Precision >= 0.85:\n",
        "      Threshold = 0.2\n",
        "      Precision = 85.00%\n",
        "      Recall = 75.00%\n",
        "      Annotated classes predicted = 2/2\n",
    ]
    assert lines[-1] == "   Precision >= 0.95: not reached\n"


def test_combined_pr_weights_classes_equally_for_recall():
    tester = make_tester()
    tester.y_true_annotated = tester.y_true_trained = np.array([[1, 1], [1, 0]])
    tester.y_pred_annotated = tester.y_pred_trained = np.array([[0.8, 0.1], [0.8, 0.2]])
    row = tester._combined_pr_table().iloc[-1]
    assert row.recall_macro_annotated == 0.5
    assert row.recall_micro_trained == pytest.approx(2 / 3)
    assert row.recall_combined == pytest.approx((0.5 + 2 / 3) / 2)
    assert row.precision_combined == 1


def test_min_segments_filters_only_macro_ap_and_its_combined_scores():
    tester = make_tester()
    tester.recording_duration = {"rec": 9.0}
    tester.annotations = {
        "rec": [Annotation(0, 6, "A"), Annotation(0, 1, "C"), Annotation(1, 2, "C")]
    }
    tester.init_y_true()
    tester.y_true_trained = tester.y_true_trained_df.iloc[:, 1:].to_numpy()
    tester.y_pred_trained = np.array(
        [[0.9, 0.95, 0.1], [0.8, 0.2, 0.3], [0.1, 0.1, 0.5]]
    )
    tester.y_true_annotated = tester.y_true_trained[:, [0, 2]]
    tester.y_pred_annotated = tester.y_pred_trained[:, [0, 2]]
    full = tester.get_pr_auc_stats()
    filtered = tester.get_pr_auc_stats(min_positives=2)
    assert full["macro_pr_auc"] == pytest.approx(2 / 3)
    assert filtered["macro_pr_auc"] == pytest.approx(1)
    assert filtered["macro_excluded"] == {"C": 1}
    assert filtered["class_pr_auc"] == full["class_pr_auc"]
    for group in ("trained", "annotated"):
        micro = f"micro_pr_auc_{group}"
        assert filtered[micro] == full[micro]
        assert filtered[f"combined_pr_auc_{group}"] == pytest.approx(
            (1 + full[micro]) / 2
        )
    with pytest.raises(ValueError, match="at least 3 positive segments"):
        tester.get_pr_auc_stats(min_positives=3)


def test_min_segments_single_annotated_class():
    tester = make_tester()
    tester.annotated_classes = ["A"]
    tester.y_true_trained = tester.y_true_annotated = np.array([[0], [1]])
    tester.y_pred_trained = tester.y_pred_annotated = np.array([[0.2], [0.9]])
    result = tester.get_pr_auc_stats(min_positives=1)
    assert result["class_pr_auc"] == {"A": 1.0}
    assert result["macro_excluded"] == {}


def test_rpt_test_min_segments_cli(tmp_path, monkeypatch):
    annotations = tmp_path / "annotations.csv"
    annotations.touch()
    monkeypatch.setattr(_reports.util, "set_logging", lambda: None)
    monkeypatch.setattr(_reports, "get_config", MagicMock())
    tester = MagicMock()
    monkeypatch.setattr("britekit.testing.per_segment_tester.PerSegmentTester", tester)
    runner = CliRunner()
    args = [
        "-a",
        str(annotations),
        "-l",
        str(tmp_path),
        "-o",
        str(tmp_path),
        "--min-segments",
    ]
    result = runner.invoke(_reports._rpt_test_cmd, [*args, "5"])
    assert result.exit_code == 0, result.output
    assert tester.call_args.kwargs["min_segments"] == 5
    for extra in (["0"], ["-1"], ["5", "-g", "block"], ["5", "-g", "recording"]):
        result = runner.invoke(_reports._rpt_test_cmd, [*args, *extra])
        assert result.exit_code != 0
        assert "--min-segments" in result.output
    tester.assert_called_once()
