import random

import pytest

from britekit.testing.iou_tester import IoUTester


def _all_pairs_iou_scores(tester, annotations, labels):
    """Reference implementation of the former all-pairs overlap graph."""
    ann_neighbors = [[] for _ in annotations]
    lbl_neighbors = [[] for _ in labels]
    for i, annotation in enumerate(annotations):
        for j, label in enumerate(labels):
            if tester._overlaps(annotation, label):
                ann_neighbors[i].append(j)
                lbl_neighbors[j].append(i)

    ann_visited = [False] * len(annotations)
    lbl_visited = [False] * len(labels)
    scores = []

    for start in range(len(annotations)):
        if ann_visited[start]:
            continue
        component_annotations = []
        component_labels = []
        stack = [(True, start)]
        while stack:
            is_annotation, index = stack.pop()
            if is_annotation:
                if ann_visited[index]:
                    continue
                ann_visited[index] = True
                component_annotations.append(index)
                stack.extend((False, j) for j in ann_neighbors[index])
            else:
                if lbl_visited[index]:
                    continue
                lbl_visited[index] = True
                component_labels.append(index)
                stack.extend((True, i) for i in lbl_neighbors[index])

        if not component_labels:
            scores.append(0.0)
            continue
        merged_annotations = tester._merge(
            [annotations[i] for i in component_annotations]
        )
        merged_labels = tester._merge(
            [(labels[j][0], labels[j][1]) for j in component_labels]
        )
        intersection = tester._intersection_length(merged_annotations, merged_labels)
        union = (
            tester._total_length(merged_annotations)
            + tester._total_length(merged_labels)
            - intersection
        )
        scores.append(intersection / union if union else 0.0)

    scores.extend(0.0 for visited in lbl_visited if not visited)
    return scores


def test_sweep_line_matches_all_pairs_overlap_graph():
    tester = IoUTester.__new__(IoUTester)
    random.seed(42)

    for _ in range(100):
        annotations = sorted(
            (start := random.random() * 20, start + random.random() * 4)
            for _ in range(random.randrange(8))
        )
        labels = sorted(
            (
                start := random.random() * 20,
                start + random.random() * 4,
                random.random(),
            )
            for _ in range(random.randrange(12))
        )

        expected = _all_pairs_iou_scores(tester, annotations, labels)
        actual = tester._iou_scores_for_pair(annotations, labels)

        assert sorted(actual) == pytest.approx(sorted(expected))


def test_iou_details_returns_matching_overall_and_recording_scores():
    tester = IoUTester.__new__(IoUTester)
    annotations = {
        "recording-1": {"A": [(0.0, 2.0)]},
        "recording-2": {"A": [(0.0, 1.0)], "B": [(2.0, 3.0)]},
    }
    labels = {
        "recording-1": {"A": [(0.0, 1.0, 0.9)]},
        "recording-2": {"A": [(0.0, 1.0, 0.9)]},
    }

    overall, recordings = tester._compute_iou_details(annotations, labels, 0.5)

    assert overall == pytest.approx((0.5 + 1.0 + 0.0) / 3)
    assert recordings == pytest.approx({"recording-1": 0.5, "recording-2": 0.5})


def test_load_labels_only_keeps_annotated_recording_class_pairs(tmp_path):
    (tmp_path / "recording-1_scores.txt").write_text("0\t1\tA;0.9\n0\t1\tB;0.8\n")
    (tmp_path / "recording-2_scores.txt").write_text("0\t1\tA;0.7\n")
    tester = IoUTester.__new__(IoUTester)
    tester.label_dir = str(tmp_path)
    annotations = {"recording-1": {"A": [(0.0, 1.0)]}}

    labels = tester._load_labels(annotations)

    assert labels == {"recording-1": {"A": [(0.0, 1.0, 0.9)]}}


def test_held_out_uses_training_scores_only_and_pools_components():
    tester = IoUTester.__new__(IoUTester)
    annotations = {
        "one": {"A": [(0, 1)]},
        "two": {"A": [(0, 1)], "B": [(1, 2)]},
        "missing": {"A": [(0, 1)]},
    }
    labels = {
        "one": {"A": [(0, 1, 0.814), (2, 3, 0.812)]},
        "two": {"A": [(0, 1, 0.813)], "unannotated": [(0, 1, 0.999)]},
    }
    # For "one", the sole eligible training score is 0.813. For "two", the optimal
    # threshold from "one" excludes the only prediction in "two".
    score, folds = tester._held_out_iou(annotations, labels)
    assert folds == {"one": (0.813, 1.0), "two": (0.814, 0.0), "missing": (0.813, 0.0)}
    assert score == pytest.approx(1 / 4)


def test_held_out_excludes_unique_scores_even_when_all_training_scores_tie():
    tester = IoUTester.__new__(IoUTester)
    annotations = {r: {"A": [(0, 1)]} for r in ("one", "two")}
    labels = {
        "one": {"A": [(0, 1, 0.9), (2, 3, 0.7)]},
        "two": {"A": [(2, 3, 0.5)]},
    }
    # Every threshold scores zero on "two". Allowing "one" to supply
    # candidates would select 0.9 and hide its false positive.
    _, folds = tester._held_out_iou(annotations, labels)
    assert folds["one"] == (0.5, 0.5)


def test_held_out_matches_exhaustive_search_and_preserves_score_order():
    tester = IoUTester.__new__(IoUTester)
    rng = random.Random(42)
    annotations = {r: {"A": [(0, 2), (3, 4)], "B": [(1, 3)]} for r in range(6)}
    labels = {
        r: {
            c: [(i, i + 1, rng.choice([0, 0.124, 0.125, 0.8, 1])) for i in range(6)]
            for c in classes
        }
        for r, classes in annotations.items()
    }
    score, folds = tester._held_out_iou(annotations, labels)
    for rec in annotations:
        train = {r: classes for r, classes in annotations.items() if r != rec}
        candidates = {s for r in train for c in train[r] for _, _, s in labels[r][c]}
        best = max(
            candidates,
            key=lambda t: (round(tester._compute_iou(train, labels, t), 12), t),
        )
        expected = tester._compute_iou({rec: annotations[rec]}, labels, best)
        assert folds[rec] == pytest.approx((best, expected))

    mapped = {
        r: {c: [(a, b, s**3) for a, b, s in rows] for c, rows in classes.items()}
        for r, classes in labels.items()
    }
    assert tester._held_out_iou(annotations, mapped)[0] == pytest.approx(score)


def test_held_out_requires_scores_from_two_recordings():
    tester = IoUTester.__new__(IoUTester)
    annotations = {"one": {"A": [(0, 1)]}}
    labels = {"one": {"A": [(0, 1, 0.5)]}}
    assert tester._held_out_iou(annotations, labels) == (None, {})
    annotations["two"] = {"B": [(0, 1)]}
    assert tester._held_out_iou(annotations, labels) == (None, {})


def test_report_held_out_independent_of_grid_and_highest_tie(tmp_path):
    import csv

    annotations = tmp_path / "annotations.csv"
    annotations.write_text(
        "recording,class,start_time,end_time\none,A,0,1\ntwo,A,0,1\n"
    )
    labels = tmp_path / "labels"
    labels.mkdir()
    for rec in ("one", "two"):
        (labels / f"{rec}_scores.txt").write_text("0\t1\tA;0.81425\n0\t1\tA;0.813\n")
    out = tmp_path / "report"
    IoUTester(str(annotations), str(labels), str(out), incr=0.5).run()
    assert (out / "summary.txt").read_text().splitlines()[:4] == [
        "Held-out IoU = 1.0000",
        "Maximum IoU = 1.0000",
        "Optimal threshold = 0.0000",
        "IoU AUC = 0.7500",
    ]
    with (out / "recordings.csv").open() as f:
        rows = list(csv.DictReader(f))
    assert [row["held_out_threshold"] for row in rows] == ["0.81425", "0.81425"]
    assert [row["iou_held_out"] for row in rows] == ["1.0000", "1.0000"]
