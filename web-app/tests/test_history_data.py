"""Tests for the session history and replay data."""

from datetime import datetime, timedelta, timezone

import mongomock
import pytest
from bson import ObjectId

from history_data import load_history, normalize_utc, utc_isoformat


def make_event(session_id, offset, name, notes, **fields):
    """Build a chord or stop event at an offset from the test session start."""
    return {
        "session_id": session_id,
        "t": START + timedelta(seconds=offset),
        "hand": "left",
        "type": "chord" if name else "stop",
        "name": name,
        "notes": notes,
        **fields,
    }


def test_history_builds_a_filtered_chronological_replay():
    """Replay includes in-range left-hand chord changes and stops."""
    db = mongomock.MongoClient()["history_test"]
    session_id = db.sessions.insert_one(make_session(START, 12)).inserted_id
    other_session_id = ObjectId()

    db.events.insert_many(
        [
            make_event(str(session_id), 12, None, []),
            make_event(session_id, 4, "F#", ["F#4", "Bb4", "Db5"]),
            make_event(str(session_id), 0, "C", ["C4", "E4", "G4"]),
            make_event(session_id, -1, "C", ["C4"]),
            make_event(session_id, 13, "C", ["C4"]),
            make_event(str(other_session_id), 5, "C", ["C4"]),
            make_event(session_id, 6, "C", ["C4"], hand="right"),
            make_event(session_id, 7, "C", ["C4"], type="note"),
        ]
    )

    history = load_history(db)

    assert len(history) == 1
    assert history[0]["events"] == [
        {"at": 0, "chord": "C", "notes": [60, 64, 67]},
        {"at": 4, "chord": "F#", "notes": [66, 70, 73]},
        {"at": 12, "chord": "Silence", "notes": []},
    ]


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

    assert not load_history(db)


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
            "started_at": "2026-11-24T18:01:00Z",
            "key": "Bb minor",
            "duration": 45,
            "dropouts": 2,
            "events": [],
        },
        {
            "date": "Nov 24, 2026 18:00 UTC",
            "started_at": "2026-11-24T18:00:00Z",
            "key": "C major",
            "duration": 12,
            "dropouts": 0,
            "events": [],
        },
    ]


@pytest.mark.parametrize(
    ("started_at", "expected"),
    [
        (datetime(2026, 11, 24, 18), "2026-11-24T18:00:00Z"),
        (
            datetime(
                2026,
                11,
                24,
                23,
                30,
                tzinfo=timezone(timedelta(hours=5, minutes=30)),
            ),
            "2026-11-24T18:00:00Z",
        ),
    ],
)
def test_history_serializes_start_times_as_utc(started_at, expected):
    """Naive UTC and offset-aware starts serialize to their correct UTC instant."""
    db = mongomock.MongoClient()["history_test"]
    db.sessions.insert_one(make_session(started_at, 12))

    history = load_history(db)

    assert history[0]["started_at"] == expected
    assert history[0]["date"] == "Nov 24, 2026 18:00 UTC"


def test_utc_isoformat_preserves_positive_offset_across_midnight():
    """A positive offset converts to the prior UTC date with a Z suffix."""
    started_at = datetime(
        2026,
        11,
        24,
        1,
        15,
        tzinfo=timezone(timedelta(hours=5, minutes=30)),
    )
    expected = datetime(2026, 11, 23, 19, 45, tzinfo=timezone.utc)

    assert normalize_utc(started_at) == expected
    serialized = utc_isoformat(started_at)
    assert serialized.endswith("Z")
    assert serialized == "2026-11-23T19:45:00Z"


def test_utc_isoformat_preserves_negative_offset_across_midnight():
    """A negative offset converts to the next UTC date with a Z suffix."""
    started_at = datetime(
        2026,
        11,
        24,
        18,
        30,
        tzinfo=timezone(timedelta(hours=-7)),
    )
    expected = datetime(2026, 11, 25, 1, 30, tzinfo=timezone.utc)

    assert normalize_utc(started_at) == expected
    serialized = utc_isoformat(started_at)
    assert serialized.endswith("Z")
    assert serialized == "2026-11-25T01:30:00Z"
