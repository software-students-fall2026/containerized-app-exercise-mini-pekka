"""Tests for music.py."""

import pytest

import music


@pytest.mark.parametrize(
    "key, scale, degree, name, notes",
    [
        ("C", "major", 1, "C", ["C4", "E4", "G4"]),
        ("C", "major", 3, "Em", ["E4", "G4", "B4"]),
        ("C", "major", 7, "Bdim", ["B4", "D5", "F5"]),
        ("C", "major", 8, "C", ["C5", "E5", "G5"]),
        ("A", "minor", 1, "Am", ["A3", "C4", "E4"]),
        ("F", "major", 4, "Bb", ["Bb3", "D4", "F4"]),
    ],
)
def test_chord_for(key, scale, degree, name, notes):
    """Chord names and notes for a few keys and degrees."""
    chord = music.chord_for(key, scale, degree)
    assert (chord["name"], chord["notes"]) == (name, notes)


def test_numerals():
    """Major chords get upper case, minor lower case, diminished a degree sign."""
    assert [music.chord_for("C", "major", d)["numeral"] for d in (1, 2, 7)] == [
        "I",
        "ii",
        "vii°",
    ]


@pytest.mark.parametrize(
    "key, scale, expected",
    [
        ("Eb", "major", True),
        ("F", "major", True),
        ("G", "major", False),
        ("D", "minor", True),
        ("E", "minor", False),
    ],
)
def test_uses_flats(key, scale, expected):
    """Flat keys and their relative minors are spelled with flats."""
    assert music.uses_flats(key, scale) is expected
