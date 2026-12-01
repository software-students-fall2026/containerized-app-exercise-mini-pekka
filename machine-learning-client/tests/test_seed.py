"""Tests for the demo history command."""

import mongomock

import seed


def test_seed_command_creates_replayable_history_without_duplicates(monkeypatch):
    """Rerunning the command keeps two sessions and their original events."""
    client = mongomock.MongoClient()
    monkeypatch.setattr(seed, "MongoClient", lambda *args, **kwargs: client)
    monkeypatch.setenv("MONGO_DBNAME", "seed_test")
    db = client["seed_test"]

    seed.main([])
    seed.main([])

    sessions = list(db.sessions.find())
    assert len(sessions) == 2
    assert {session["key"] for session in sessions} == {"C", "Bb"}
    assert db.events.count_documents({}) == 8

    for session in sessions:
        events = list(db.events.find({"session_id": str(session["_id"])}).sort("t", 1))
        assert [event["type"] for event in events] == [
            "chord",
            "chord",
            "chord",
            "stop",
        ]
        assert all(event["notes"] for event in events[:-1])
        assert events[-1]["notes"] == []
        assert session["started_at"] < events[0]["t"]
        assert events[-1]["t"] < session["ended_at"]


def test_clear_command_preserves_recorded_history(monkeypatch):
    """Clearing demo data leaves existing sessions and events intact."""
    client = mongomock.MongoClient()
    monkeypatch.setattr(seed, "MongoClient", lambda *args, **kwargs: client)
    monkeypatch.setenv("MONGO_DBNAME", "seed_test")
    db = client["seed_test"]
    session_id = db.sessions.insert_one({"key": "D"}).inserted_id
    event_id = db.events.insert_one({"session_id": str(session_id)}).inserted_id

    seed.main([])
    seed.main(["--clear"])
    seed.main(["--clear"])

    assert list(db.sessions.find()) == [{"_id": session_id, "key": "D"}]
    assert list(db.events.find()) == [
        {"_id": event_id, "session_id": str(session_id)},
    ]
