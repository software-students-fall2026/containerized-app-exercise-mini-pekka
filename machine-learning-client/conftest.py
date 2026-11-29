"""Shared test fixtures for the ML client."""

# pylint: disable=redefined-outer-name

import mongomock
import pytest

from app import create_app


class FakeClock:
    """A clock the tests move forward by hand, in ms."""

    def __init__(self):
        self.now = 0.0

    def __call__(self):
        return self.now

    def advance(self, ms):
        """Move time forward."""
        self.now += ms


def fake_hand(fingers):
    """21 fake points where the given (thumb, index, middle, ring, pinky) are up."""
    points = [(0.5, 0.9)] * 21  # everything starts at the wrist
    points[17] = (0.3, 0.7)  # base of the pinky
    points[2] = (0.4, 0.7)  # base of the thumb
    points[4] = (0.5, 0.7) if fingers[0] else (0.35, 0.7)  # thumb tip
    for up, tip, joint in zip(fingers[1:], (8, 12, 16, 20), (6, 10, 14, 18)):
        points[joint] = (0.5, 0.8)
        points[tip] = (0.5, 0.6) if up else (0.5, 0.85)
    return points


@pytest.fixture
def make_hand():
    """Builds fake hand points for a pose."""
    return fake_hand


@pytest.fixture
def db():
    """An in-memory database."""
    return mongomock.MongoClient()["test"]


@pytest.fixture
def clock():
    """A fake clock starting at 0 ms."""
    return FakeClock()


@pytest.fixture
def app(db, clock):
    """The app wired to the fake db and clock. pytest-flask builds `client` from this."""
    return create_app(db=db, clock=clock)
