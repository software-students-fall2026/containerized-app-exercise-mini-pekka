"""Tests for right-hand melody detection."""

import pytest

from logic import detect_right_hand
from music import note_for


def make_hand(x=0.5, pinching=False):
    """Create fake hand landmarks without MediaPipe."""
    points = [(x, 0.5)] * 21

    points[0] = (x, 0.8)
    points[9] = (x, 0.5)

    for tip, joint in zip(
        (8, 12, 16, 20), (6, 10, 14, 18)
    ):
        points[tip] = (x, 0.2)
        points[joint] = (x, 0.4)

    points[4] = (
        (x, 0.21) if pinching else (x, 0.6)
    )

    return points


def test_missing_hand():
    """A missing hand should not produce a note lane."""
    result = detect_right_hand(None, 1.0)

    assert result["hand_found"] is False
    assert result["pinching"] is False
    assert result["lane"] is None


def test_pinch_detected():
    """Nearby thumb and index tips should register a pinch."""
    result = detect_right_hand(make_hand(pinching=True), 1.0)

    assert result["hand_found"] is True
    assert result["pinching"] is True


def test_open_hand():
    """Separated fingertips should not register a pinch."""
    result = detect_right_hand(make_hand(), 1.0)

    assert result["pinching"] is False


def test_fist():
    """A closed fist should not activate melody playback."""
    points = [(0.5, 0.5)] * 21
    points[0] = (0.5, 0.8)

    result = detect_right_hand(points, 1.0)

    assert result["fist"] is True
    assert result["pinching"] is False


@pytest.mark.parametrize(
    "x, expected",
    [(0.99, 1), (0.7, 3), (0.01, 8)],
)
def test_lane_mapping(x, expected):
    """Horizontal positions map to mirrored melody lanes."""
    result = detect_right_hand(make_hand(x=x), 1.0)

    assert result["lane"] == expected


def test_major_scale_notes():
    """C major should return the eight expected notes."""
    notes = [
        note_for("C", "major", degree)
        for degree in range(1, 9)
    ]

    assert notes == [
        "C4", "D4", "E4", "F4",
        "G4", "A4", "B4", "C5",
    ]


def test_minor_scale_note():
    """The third degree of C minor should be E flat."""
    assert note_for("C", "minor", 3) == "Eb4"


@pytest.mark.parametrize("degree", [0, 9])
def test_invalid_degree(degree):
    """Invalid scale degrees should be rejected."""
    with pytest.raises(ValueError):
        note_for("C", "major", degree)