"""Tests for the web app's session endpoints."""

from datetime import datetime, timedelta, timezone
from unittest.mock import patch

import mongomock
import pytest
from bson import ObjectId
from pymongo.errors import PyMongoError

import app as app_module
from app import create_app


@pytest.fixture(name="db")
def fixture_db():
    """Provide an isolated in-memory MongoDB database."""
    return mongomock.MongoClient().gesture_piano


@pytest.fixture
def app(db):
    """Create the Flask app with the test database injected."""
    return create_app({"TESTING": True, "HISTORY_DB": db})


def utc_datetime(value):
    """Normalize a MongoDB datetime to aware UTC for assertions."""
    if value.tzinfo is None:
        return value.replace(tzinfo=timezone.utc)
    return value.astimezone(timezone.utc)


def test_start_session_creates_document(client, db):
    """A valid request creates and returns a persisted session."""
    before = datetime.now(timezone.utc)
    response = client.post("/api/session/start", json={"key": "C", "scale": "major"})
    after = datetime.now(timezone.utc)

    assert response.status_code == 201
    data = response.get_json()
    assert set(data) == {"session_id"}
    assert ObjectId.is_valid(data["session_id"])

    sessions = list(db.sessions.find())
    assert len(sessions) == 1
    session = sessions[0]
    assert str(session["_id"]) == data["session_id"]
    assert session["key"] == "C"
    assert session["scale"] == "major"
    assert isinstance(session["started_at"], datetime)
    started_at = utc_datetime(session["started_at"])
    assert before - timedelta(seconds=1) <= started_at <= after + timedelta(seconds=1)
    assert session["ended_at"] is None
    assert session["dropouts"] == 0


def test_start_session_creates_separate_sessions(client, db):
    """Multiple start requests receive distinct IDs and retain their settings."""
    first = client.post("/api/session/start", json={"key": "C", "scale": "major"})
    second = client.post("/api/session/start", json={"key": "Bb", "scale": "minor"})

    assert first.status_code == 201
    assert second.status_code == 201
    first_id = first.get_json()["session_id"]
    second_id = second.get_json()["session_id"]
    assert first_id != second_id

    sessions = {str(session["_id"]): session for session in db.sessions.find()}
    assert len(sessions) == 2
    assert (sessions[first_id]["key"], sessions[first_id]["scale"]) == (
        "C",
        "major",
    )
    assert (sessions[second_id]["key"], sessions[second_id]["scale"]) == (
        "Bb",
        "minor",
    )


@pytest.mark.parametrize(
    ("body", "content_type"),
    [
        ("", None),
        ("{", "application/json"),
        ("[]", "application/json"),
        ("null", "application/json"),
    ],
)
def test_start_session_rejects_invalid_json(client, db, body, content_type):
    """Missing, malformed, and non-object JSON bodies receive a 400."""
    response = client.post("/api/session/start", data=body, content_type=content_type)

    assert response.status_code == 400
    assert response.get_json() == {"error": "Request body must be a JSON object."}
    assert db.sessions.count_documents({}) == 0


@pytest.mark.parametrize(
    ("body", "error"),
    [
        ({"scale": "major"}, "Both key and scale are required."),
        ({"key": "C"}, "Both key and scale are required."),
        ({}, "Both key and scale are required."),
        ({"key": 1, "scale": "major"}, "Both key and scale are required."),
        ({"key": "C", "scale": 1}, "Both key and scale are required."),
        ({"key": "", "scale": "major"}, "Unsupported key."),
        ({"key": "C", "scale": ""}, "Unsupported scale."),
        ({"key": "H", "scale": "major"}, "Unsupported key."),
        ({"key": "C", "scale": "lydian"}, "Unsupported scale."),
    ],
)
def test_start_session_rejects_invalid_fields(client, db, body, error):
    """Missing, invalid, and unsupported settings do not create sessions."""
    response = client.post("/api/session/start", json=body)

    assert response.status_code == 400
    assert response.get_json() == {"error": error}
    assert db.sessions.count_documents({}) == 0


@pytest.mark.parametrize("key", app_module.SUPPORTED_KEYS)
@pytest.mark.parametrize("scale", app_module.SUPPORTED_SCALES)
def test_start_session_accepts_supported_settings(client, db, key, scale):
    """Every supported key, including accidentals, works with each supported scale."""
    response = client.post("/api/session/start", json={"key": key, "scale": scale})

    assert response.status_code == 201
    session_id = response.get_json()["session_id"]
    session = db.sessions.find_one({"_id": ObjectId(session_id)})
    assert session["key"] == key
    assert session["scale"] == scale


def test_start_session_handles_database_failure(client, db):
    """An insert failure returns a safe service error without creating a session."""
    with patch.object(
        db.sessions,
        "insert_one",
        side_effect=PyMongoError("private database detail"),
    ) as insert_one:
        response = client.post(
            "/api/session/start", json={"key": "C", "scale": "major"}
        )

    insert_one.assert_called_once()
    assert response.status_code == 503
    assert response.get_json() == {"error": "Could not create session."}
    assert "private database detail" not in response.get_data(as_text=True)
    assert db.sessions.count_documents({}) == 0
