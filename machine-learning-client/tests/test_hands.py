"""Tests for hands.py. The real model never loads; the landmarker is faked."""

from types import SimpleNamespace

import cv2
import numpy as np
import pytest

import hands


def make_jpeg(width=30, height=20):
    """A small black JPEG."""
    ok, buffer = cv2.imencode(".jpg", np.zeros((height, width, 3), dtype=np.uint8))
    assert ok
    return buffer.tobytes()


def fake_landmarker(label):
    """A stand-in landmarker that always finds one hand with the given label."""
    point = SimpleNamespace(x=0.1, y=0.2)
    result = SimpleNamespace(
        hand_landmarks=[[point] * 21],
        handedness=[[SimpleNamespace(category_name=label)]],
    )
    return SimpleNamespace(detect=lambda _image: result)


def test_decode_jpeg():
    """A real JPEG decodes to an RGB array of the right size."""
    assert hands.decode_jpeg(make_jpeg()).shape == (20, 30, 3)


def test_decode_jpeg_rejects_garbage():
    """Bytes that aren't an image raise ValueError."""
    with pytest.raises(ValueError):
        hands.decode_jpeg(b"not an image")


def test_find_hands_swaps_labels(monkeypatch):
    """With the swap on, MediaPipe's label is flipped; points and aspect come back."""
    monkeypatch.setattr(hands, "get_landmarker", lambda: fake_landmarker("Right"))
    monkeypatch.setattr(hands, "SWAP_HANDEDNESS", True)
    found, aspect = hands.find_hands(make_jpeg())
    assert found == [{"label": "Left", "points": [(0.1, 0.2)] * 21}]
    assert aspect == 1.5


def test_find_hands_without_swap(monkeypatch):
    """With the swap turned off, labels pass through."""
    monkeypatch.setattr(hands, "get_landmarker", lambda: fake_landmarker("Right"))
    monkeypatch.setattr(hands, "SWAP_HANDEDNESS", False)
    found, _ = hands.find_hands(make_jpeg())
    assert found[0]["label"] == "Right"


def test_find_hands_no_hands(monkeypatch):
    """No hands gives an empty list."""
    empty = SimpleNamespace(hand_landmarks=[], handedness=[])
    landmarker = SimpleNamespace(detect=lambda _image: empty)
    monkeypatch.setattr(hands, "get_landmarker", lambda: landmarker)
    assert hands.find_hands(make_jpeg()) == ([], 1.5)


def test_get_landmarker_options(monkeypatch):
    """The landmarker is set up for single images, two hands and our model file."""
    monkeypatch.setattr(
        hands.vision.HandLandmarker, "create_from_options", lambda options: options
    )
    hands.get_landmarker.cache_clear()
    try:
        options = hands.get_landmarker()
        assert options.num_hands == 2
        assert options.running_mode == hands.vision.RunningMode.IMAGE
        assert options.base_options.model_asset_path == hands.MODEL_PATH
    finally:
        hands.get_landmarker.cache_clear()
