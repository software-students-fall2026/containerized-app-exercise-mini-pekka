"""Tests for the session history and replay data."""

from datetime import datetime, timedelta, timezone

import mongomock
from bson import ObjectId

from history_data import load_history


START = datetime(2026, 11, 24, 18, tzinfo=timezone.utc)


def make_session(started_at, duration, **fields):
    """Build a session document with the fields used by the history loader."""
    return {
        "started_at": started_at,
        "ended_at": started_at + timedelta(seconds=duration),
        "key": "C",
        "scale": "major",
        **fields,
    }


def test_empty_database_has_no_history():
    """An empty database yields an empty session list."""
    db = mongomock.MongoClient()["history_test"]

    assert load_history(db) == []


def test_history_returns_completed_sessions_newest_first():
    """Only completed, positive-duration sessions appear in history."""
    db = mongomock.MongoClient()["history_test"]
    db.sessions.insert_many(
        [
            make_session(START, 12),
            make_session(START + timedelta(minutes=2), 20, ended_at=None),
            make_session(START + timedelta(minutes=3), 0),
            make_session(START + timedelta(minutes=4), -1),
            make_session(
                START + timedelta(minutes=1),
                45,
                key="Bb",
                scale="minor",
                dropouts=2,
            ),
        ]
    )

    assert load_history(db) == [
        {
            "date": "Nov 24, 2026 18:01 UTC",
            "key": "Bb minor",
            "duration": 45,
            "dropouts": 2,
            "events": [],
        },
        {
            "date": "Nov 24, 2026 18:00 UTC",
            "key": "C major",
            "duration": 12,
            "dropouts": 0,
            "events": [],
        },
    ]