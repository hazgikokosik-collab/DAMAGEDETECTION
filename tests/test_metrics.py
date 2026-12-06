import math

import numpy as np
import pytest

from paintdefect.metrics import (
    best_threshold,
    compute_metrics,
    filter_by_conf,
    format_table,
    match_image,
    threshold_sweep,
    wilson_lower,
)


def test_match_image_iou_03_hit():
    gt = [[0, 0, 100, 100]]
    # IoU = 50*100 / (100*100 + 50*100... ) -> pred 50..150: inter 5000, union 15000 -> 0.333
    assert match_image(gt, [[50, 0, 150, 100]]).gt_hit == 1
    # IoU 0.25 -> pudło + FP
    m = match_image(gt, [[60, 0, 160, 100]])
    assert m.gt_hit == 0 and m.fp == 1


def test_match_image_no_gt_and_no_pred():
    assert match_image([], [[0, 0, 1, 1]]).fp == 1
    m = match_image([[0, 0, 1, 1]], [])
    assert m.n_gt == 1 and m.gt_hit == 0


def test_long_box_can_hit_two_gt():
    gt = [[0, 0, 100, 10], [100, 0, 200, 10]]
    m = match_image(gt, [[0, 0, 200, 10]])
    assert m.gt_hit == 2 and m.fp == 0


def test_compute_metrics_image_level():
    gts = [np.array([[0, 0, 10, 10]]), np.array([[0, 0, 10, 10], [50, 50, 60, 60]]), np.zeros((0, 4)),
           np.zeros((0, 4))]
    preds = [np.array([[0, 0, 10, 10]]), np.array([[90, 90, 99, 99]]), np.array([[1, 1, 2, 2]]), np.zeros((0, 4))]
    m = compute_metrics(gts, preds)
    assert m.n_gt == 3 and m.gt_hit == 1
    assert m.recall == pytest.approx(1 / 3)
    assert m.fp_boxes == 2 and m.fp_per_image == pytest.approx(0.5)
    assert m.defect_images == 2 and m.defect_images_detected == 2 and m.image_recall == 1.0
    assert m.clean_images == 2 and m.clean_images_alarm == 1 and m.image_false_alarm_rate == 0.5


def test_threshold_sweep_picks_highest_threshold_with_target_recall():
    gts = [np.array([[0, 0, 10, 10]]), np.array([[0, 0, 10, 10]]), np.zeros((0, 4))]
    preds = [np.array([[0, 0, 10, 10, 0.9]]), np.array([[0, 0, 10, 10, 0.3]]),
             np.array([[0, 0, 5, 5, 0.2]])]
    sweep = threshold_sweep(gts, lambda t: [filter_by_conf(p, t) for p in preds], [0.1, 0.25, 0.3, 0.5, 0.9])
    rec = {m.threshold: m.recall for m in sweep}
    assert rec[0.3] == 1.0 and rec[0.5] == 0.5
    best = best_threshold(sweep, 0.95)
    assert best.threshold == 0.3
    assert best.image_false_alarm_rate == 0.0
    assert best_threshold(sweep, 1.01) is None
    assert "próg" in format_table(sweep)


def test_wilson():
    assert math.isnan(wilson_lower(0, 0))
    assert 0.8 < wilson_lower(95, 100) < 0.95
    assert wilson_lower(10, 10) < 1.0
