"""Tests for the Flask history route."""

import json
from datetime import datetime, timedelta, timezone

import mongomock
import pytest

from pymongo.errors import PyMongoError

import app as web_app


@pytest.fixture(name="history_db")
def fixture_history_db():
    """Provide an isolated database for each route test."""
    return mongomock.MongoClient()["history_route_test"]


@pytest.fixture(name="history_client")
def fixture_history_client(history_db):
    """Create a Flask test client backed by the in-memory database."""
    app = web_app.create_app({"TESTING": True, "HISTORY_DB": history_db})
    return app.test_client()


def read_history_payload(response):
    """Decode the JSON that the page passes to its replay script."""
    html = response.get_data(as_text=True)
    _, marker, remainder = html.partition(
        '<script id="history-data" type="application/json">'
    )
    assert marker, "Missing the history JSON script"
    payload, closing_tag, _ = remainder.partition("</script>")
    assert closing_tag, "Missing the closing tag for the history JSON script"
    return json.loads(payload)


def test_history_page_includes_saved_sessions(history_client, history_db):
    """The page embeds a saved session and its replay events."""
    start = datetime(2026, 11, 24, 18, tzinfo=timezone.utc)
    session_id = history_db.sessions.insert_one(
        {
            "started_at": start,
            "ended_at": start + timedelta(seconds=12),
            "key": "C",
            "scale": "major",
            "dropouts": 1,
        }
    ).inserted_id
    history_db.events.insert_one(
        {
            "session_id": str(session_id),
            "t": start + timedelta(seconds=3),
            "hand": "left",
            "type": "chord",
            "name": "C",
            "notes": ["C4", "E4", "G4"],
        }
    )

    response = history_client.get("/history")

    assert response.status_code == 200
    assert read_history_payload(response) == [
        {
            "date": "Nov 24, 2026 18:00 UTC",
            "started_at": "2026-11-24T18:00:00Z",
            "key": "C major",
            "duration": 12,
            "dropouts": 1,
            "events": [{"at": 3, "chord": "C", "notes": [60, 64, 67]}],
        }
    ]
    assert (
        b'<time datetime="2026-11-24T18:00:00Z">' b"Nov 24, 2026 18:00 UTC</time>"
    ) in response.data


def test_history_page_handles_an_empty_database(history_client):
    """An empty database still yields a successful history response."""
    response = history_client.get("/history")

    assert response.status_code == 200
    assert not read_history_payload(response)
    assert b"No sessions yet" in response.data
    assert b'role="alert"' not in response.data


def test_history_page_returns_503_on_database_error(history_client, monkeypatch):
    """A failed history query returns a 503 and renders an error alert."""

    def fail_to_load(_db):
        raise PyMongoError("database unavailable")

    monkeypatch.setattr(web_app, "load_history", fail_to_load)

    response = history_client.get("/history")

    assert response.status_code == 503
    assert not read_history_payload(response)
    assert b'role="alert"' in response.data
    assert b"Refresh to try again." in response.data
