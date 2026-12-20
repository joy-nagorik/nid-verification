"""Port of ActiveLivenessRulesTests.cs, and checks of the FaceAiSharp pre- and post-processing."""

import numpy as np
import pytest

from app.active import BLINK, STRAIGHT, TURN_LEFT, TURN_RIGHT
from app.faceaisharp import (
    ARCFACE_TEMPLATE,
    FrameSignals,
    align_face,
    alignment_matrix,
    away_from_zero,
    eye_input,
    judge,
    non_max_suppression,
    scrfd_faces,
    scrfd_input,
    yaw_degrees,
)
from app.images import Face
from app.rotation import find_upright_rotation, is_upright


def face(yaw=0.0, closed=False):
    return FrameSignals(1, yaw, closed)


# --- ActiveLivenessRulesTests ---


def test_passes_a_blink_seen_open_closed_open():
    outcome = judge(BLINK, [face(), face(closed=None), face(closed=True), face(closed=True), face()])

    assert outcome.passed
    assert outcome.best_frame == 2


def test_fails_a_blink_that_never_reopens():
    outcome = judge(BLINK, [face(), face(), face(closed=True), face(closed=True), face(closed=True)])

    assert not outcome.passed


def test_needs_the_turn_in_the_asked_direction():
    left = [face(), face(10), face(24), face(28), face(5)]

    assert judge(TURN_LEFT, left).passed
    assert not judge(TURN_RIGHT, left).passed
    assert judge(TURN_LEFT, left).detail == "Turned about 28° to the left (needs 20° in at least 2 frames)."
    assert judge(TURN_RIGHT, left).detail == "Turned about 0° to the right (needs 20° in at least 2 frames)."


def test_fails_when_the_face_is_mostly_missing():
    outcome = judge(STRAIGHT, [face(), FrameSignals(0), FrameSignals(0), face(), face()])

    assert not outcome.passed
    assert "only 3 of 5" in outcome.detail


def test_estimates_the_head_turn_from_the_nose_position():
    def points(nose_x):
        return [(100, 100), (200, 100), (nose_x, 140), (115, 180), (185, 180)]

    assert yaw_degrees(points(150)) == pytest.approx(0, abs=0.1)
    # Nose towards the right of the image: turned to the person's own left.
    assert 20 <= yaw_degrees(points(170)) <= 30
    assert -30 <= yaw_degrees(points(130)) <= -20


def test_other_rule_messages_match_the_service():
    assert judge(STRAIGHT, [face()] * 4).detail == "Only 4 frames were captured; at least 5 are needed."
    assert judge(STRAIGHT, [face()] * 3 + [FrameSignals(2)] * 2).detail == "More than one face was visible."
    assert judge(STRAIGHT, [face()] * 5).detail == "Facing the camera in 5 frames."
    assert judge(BLINK, [face()] * 5).detail == "No full blink was seen."
    assert away_from_zero(2.5) == 3 and away_from_zero(-2.5) == -3


# --- Pre- and post-processing ---


def test_scrfd_input_pads_to_a_multiple_of_32_without_scaling_small_pictures():
    picture = np.full((50, 100, 3), 255, dtype=np.uint8)

    tensor, scale = scrfd_input(picture)

    assert tensor.shape == (1, 3, 64, 128)
    assert scale == 1
    assert tensor[0, :, 0, 0].tolist() == pytest.approx([0.5, 0.5, 0.5])
    # Padding is black, at the bottom and on the right.
    assert tensor[0, :, 63, 127].tolist() == [-0.5, -0.5, -0.5]


def test_scrfd_input_scales_large_pictures_into_640_by_640():
    picture = np.full((600, 1000, 3), 255, dtype=np.uint8)

    tensor, scale = scrfd_input(picture)

    assert tensor.shape == (1, 3, 640, 640)
    assert scale == pytest.approx(1 / 0.64)
    assert tensor[0, 0, 383, 639] == pytest.approx(0.5)
    assert tensor[0, 0, 384, 0] == -0.5


def test_scrfd_outputs_are_decoded_around_anchor_centres():
    # A 32 x 32 input: stride 8 has 4 x 4 positions with two anchors each.
    outputs = [np.zeros((32, 1)), np.zeros((8, 1)), np.zeros((2, 1))]
    outputs[0][2 * (1 * 4 + 2)] = 0.9  # row 1, column 2: centre (16, 8)
    boxes = [np.ones((32, 4)), np.ones((8, 4)), np.ones((2, 4))]
    points = [np.zeros((32, 10)), np.zeros((8, 10)), np.zeros((2, 10))]

    (found,) = scrfd_faces([*outputs, *boxes, *points], 32, 2.0)

    # Distances of one stride on each side, then everything times the scale.
    assert (found.left, found.top, found.width, found.height) == (16, 0, 32, 32)
    assert found.landmarks[0] == (32, 16)
    assert found.confidence == pytest.approx(0.9)


def test_non_max_suppression_keeps_the_best_of_overlapping_boxes():
    boxes = np.array([[0, 0, 100, 100], [5, 5, 105, 105], [200, 200, 250, 250]], dtype=np.float32)

    assert non_max_suppression(boxes, 0.4) == [0, 2]


def test_alignment_of_a_face_already_on_the_template_changes_nothing():
    assert alignment_matrix([tuple(p) for p in ARCFACE_TEMPLATE]) == pytest.approx(np.array([[1, 0, 0], [0, 1, 0]]), abs=1e-9)


def test_alignment_scales_and_moves_the_face_onto_the_template():
    rng = np.random.default_rng(1)
    picture = rng.integers(0, 255, (400, 400, 3), dtype=np.uint8)
    landmarks = [(100 + 2 * x, 50 + 2 * y) for x, y in ARCFACE_TEMPLATE]

    aligned = align_face(picture, landmarks)

    assert aligned.shape == (112, 112, 3)
    # The pixel at template (56, 56) comes from picture (212, 162), smoothed by the halving.
    assert np.abs(aligned[56, 56].astype(int) - picture[160:165, 210:215].mean(axis=(0, 1))).max() < 60


def test_eye_input_is_bgr_shifted_by_one_half():
    crop = np.zeros((20, 20, 3), dtype=np.uint8)
    crop[:, :, 0] = 255  # red

    tensor = eye_input(crop)

    assert tensor.shape == (1, 3, 32, 32)
    assert tensor[0, :, 16, 16].tolist() == pytest.approx([-0.5, -0.5, 0.5])


def test_upright_rotation_keeps_a_confident_upright_face():
    upright = Face(0, 0, 10, 10, 0.8, ((2, 2), (8, 2), (5, 5), (3, 8), (7, 8)))
    calls = []

    def detect(picture):
        calls.append(picture.shape)
        return [upright]

    assert is_upright(upright)
    assert find_upright_rotation(np.zeros((10, 20, 3), dtype=np.uint8), detect) == 0
    assert len(calls) == 1
