import json

import pytest

from rmldnet.evaluation.tusimple_score import score_tusimple

ROWS = list(range(0, 200, 10))


def _constant(x):
    return [x] * len(ROWS)


def _label(name, lanes):
    return {"raw_file": name, "lanes": lanes, "h_samples": ROWS}


def _prediction(name, lanes, runtime=0):
    return {"raw_file": name, "lanes": lanes, "run_time": runtime}


def _score(tmp_path, predictions, labels):
    paths = []
    for name, frames in (("predictions", predictions), ("labels", labels)):
        path = tmp_path / f"{name}.jsonl"
        path.write_text("\n".join(json.dumps(frame) for frame in frames), encoding="utf8")
        paths.append(path)
    return score_tusimple(*paths)


def test_frame_averages_and_strict_runtime_gate(tmp_path):
    lanes = [_constant(100)]
    labels = [_label(name, lanes) for name in ("edge", "gated", "empty")]
    predictions = [
        _prediction("empty", []),
        _prediction("edge", lanes, runtime=200),
        _prediction("gated", lanes, runtime=200.01),
    ]

    report = _score(tmp_path, predictions, labels)

    assert report["frames"] == 3
    assert report["accuracy"] == pytest.approx(1 / 3)
    assert report["false_positive_rate"] == 0
    assert report["false_negative_rate"] == pytest.approx(2 / 3)
    assert report["runtime_gate_ms"] == 200
    assert report["runtime_gated_images"] == 1
    json.dumps(report, allow_nan=False)


def test_reusing_detection_preserves_historical_negative_fp(tmp_path):
    report = _score(
        tmp_path,
        [_prediction("frame", [_constant(100)])],
        [_label("frame", [_constant(100), _constant(105)])],
    )

    assert report["accuracy"] == 1
    assert report["false_positive_rate"] == -1
    assert report["false_negative_rate"] == 0


@pytest.mark.parametrize(
    ("detected_lane", "labeled_lane", "expected_accuracy", "expected_miss"),
    [
        (_constant(120), _constant(100), 0, 1),
        ([row + 124 for row in ROWS], [row + 100 for row in ROWS], 1, 0),
        ([100] * 15 + [125] * 3 + [-8] * 2, [100] * 18 + [-2] * 2, 0.85, 0),
        ([100] * 14 + [125] * 4 + [-8] * 2, [100] * 18 + [-2] * 2, 0.8, 1),
    ],
)
def test_point_tolerance_and_lane_match(
    tmp_path, detected_lane, labeled_lane, expected_accuracy, expected_miss
):
    report = _score(
        tmp_path, [_prediction("frame", [detected_lane])], [_label("frame", [labeled_lane])]
    )

    assert report["accuracy"] == pytest.approx(expected_accuracy)
    assert report["false_positive_rate"] == expected_miss
    assert report["false_negative_rate"] == expected_miss


def test_excess_detections_gate_does_not_count_as_a_timeout(tmp_path):
    report = _score(
        tmp_path,
        [_prediction("frame", [_constant(x) for x in (100, 200, 300, 400)])],
        [_label("frame", [_constant(100)])],
    )

    assert report["accuracy"] == 0
    assert report["false_positive_rate"] == 0
    assert report["false_negative_rate"] == 1
    assert report["runtime_gated_images"] == 0


def test_more_than_four_labels_excludes_one_worst_lane(tmp_path):
    labels = [_label("frame", [_constant(x) for x in (100, 200, 300, 400, 500)])]
    predictions = [_prediction("frame", [_constant(x) for x in (100, 200, 300)])]

    report = _score(tmp_path, predictions, labels)

    assert report["accuracy"] == 0.75
    assert report["false_positive_rate"] == 0
    assert report["false_negative_rate"] == 0.25


@pytest.mark.parametrize(
    ("predictions", "labels", "message"),
    [
        ([], [], "labels contain no frames"),
        ([_prediction("a", [])], [_label("b", [])], "1 missing, 1 unexpected"),
        ([_prediction("a", []), _prediction("a", [])], [_label("a", [])], "in predictions"),
        ([_prediction("a", [])], [_label("a", []), _label("a", [])], "in labels"),
        (
            [{**_prediction("a", []), "h_samples": list(reversed(ROWS))}],
            [_label("a", [])],
            "h_samples do not match",
        ),
        ([_prediction("a", [[100]])], [_label("a", [])], "one x coordinate"),
        ([_prediction("a", [], runtime=float("nan"))], [_label("a", [])], "run_time"),
        ([_prediction("a", [], runtime=-1)], [_label("a", [])], "run_time"),
    ],
)
def test_rejects_malformed_or_incomplete_joins(tmp_path, predictions, labels, message):
    with pytest.raises(ValueError, match=message):
        _score(tmp_path, predictions, labels)
