from dataclasses import replace

import numpy as np
import pytest

from rmldnet.config import InferenceConfig
from rmldnet.datasets.records import Record
from rmldnet.evaluation.experiments import ablation_plan, paired_summary, summary
from rmldnet.evaluation.metrics import Counts, harmonic_audit, lane_matches
from rmldnet.evaluation.sequence import TemporalScores, contiguous_records
from rmldnet.inference.lanes import Lane
from rmldnet.inference.tracking import LaneTracker


def lane(position, id=None):
    y = np.linspace(0.3, 0.98, 20)
    return Lane(np.column_stack((position + 0.1 * (y - 0.85), y)), 0.9, id)


def test_counts_and_rounding():
    counts = Counts()
    counts.update([True, True, False, False], [True, False, True, False])
    assert counts.segmentation()["f1"] == 0.5
    assert counts.segmentation()["miou"] == pytest.approx(1 / 3)
    assert harmonic_audit(95.8, 96.2, 92.5)["compatible_after_rounding"] is False
    assert harmonic_audit(80.0, 80.0, 80.0)["compatible_after_rounding"]


def test_lane_count_uses_one_to_one_matching():
    assert len(lane_matches([lane(0.5), lane(0.5)], [lane(0.5)], (64, 96), 5)) == 1
    assert not lane_matches([], [lane(0.5)], (64, 96), 5)


def test_tracker_lifecycle():
    config = replace(InferenceConfig(), max_misses=2)
    tracker = LaneTracker(config)
    assert tracker.step([lane(0.4), lane(0.7)], 0) == []
    result = tracker.step([lane(0.701), lane(0.402)], 0.05)
    assert [item.track_id for item in result] == [1, 2]
    assert all(item.predicted for item in tracker.step([], 0.1))
    tracker.step([], 0.15)
    assert tracker.step([], 0.20) == []
    with pytest.raises(ValueError, match="strictly increasing"):
        tracker.step([], 0.20)
    tracker.reset()
    assert tracker.previous_time is None


def test_sequence_requirements_and_scoring():
    records = [Record(f"{i}.jpg", [], "drive", i, i / 20) for i in range(3)]
    assert list(contiguous_records(reversed(records)))[0][1] == records
    with pytest.raises(ValueError):
        list(contiguous_records([records[0], records[2]]))
    score = TemporalScores((64, 96), 5)
    score.step([lane(0.4, 1)], [lane(0.4)])
    score.step([lane(0.42, 2)], [lane(0.42)])
    result = score.report()
    assert result["continuity"] == 1
    assert result["id_changes"] == 1
    assert result["mean_normalized_motion_error"] == pytest.approx(0)


def test_factorial_and_statistics():
    assert len({condition["id"] for condition in ablation_plan()}) == 8
    assert summary([0.8])["ci95"] is None
    assert paired_summary({1: 0.8, 2: 0.7}, {1: 0.7, 2: 0.6})["mean"] == pytest.approx(0.1)
