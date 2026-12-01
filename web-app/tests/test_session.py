"""Tests for the web app's session endpoints."""

from datetime import datetime, timedelta, timezone
from unittest.mock import Mock, patch

import mongomock
import pytest
import requests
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


def create_active_session(client, key="Bb", scale="minor"):
    """Create an active session through the production start endpoint."""
    response = client.post("/api/session/start", json={"key": key, "scale": scale})
    assert response.status_code == 201
    return response.get_json()["session_id"]


def test_frame_forwards_session_and_returns_complete_ml_response(client, db):
    """Forward frame data with stored settings and preserve all ML response fields."""
    session_id = create_active_session(client)
    image = "original-base64-image=="
    expected_response = {
        "hand_found": True,
        "left": {"degree": 3, "chord": "Em", "notes": ["E4", "G4", "B4"]},
        "hands": [{"label": "Left", "points": [[0.1, 0.2]]}],
        "right": {
            "pinch": True,
            "lane": 2,
            "note": "E4",
            "fist": False,
        },
        "melody_events": [{"type": "note_on", "note": "E4"}],
    }
    upstream_response = Mock(status_code=200, ok=True)
    upstream_response.json.return_value = expected_response
    client.application.config["ML_CLIENT_URL"] = "http://ml-client.test:5001/"

    with patch("app.requests.post", return_value=upstream_response) as post:
        response = client.post(
            "/api/frame", json={"session_id": session_id, "image": image}
        )

    assert response.status_code == 200
    assert response.get_json() == expected_response
    post.assert_called_once_with(
        "http://ml-client.test:5001/analyze",
        json={
            "session_id": session_id,
            "image": image,
            "key": "Bb",
            "scale": "minor",
        },
        timeout=10,
    )
    assert db.events.count_documents({}) == 0


@pytest.mark.parametrize(
    ("request_args", "error"),
    [
        ({}, "Request body must be a JSON object."),
        (
            {"data": "{", "content_type": "application/json"},
            "Request body must be a JSON object.",
        ),
        ({"json": []}, "Request body must be a JSON object."),
        (
            {"data": "null", "content_type": "application/json"},
            "Request body must be a JSON object.",
        ),
        ({"json": {"image": "frame"}}, "A nonempty session_id is required."),
        (
            {"json": {"session_id": "", "image": "frame"}},
            "A nonempty session_id is required.",
        ),
        (
            {"json": {"session_id": "   ", "image": "frame"}},
            "A nonempty session_id is required.",
        ),
        (
            {"json": {"session_id": 42, "image": "frame"}},
            "A nonempty session_id is required.",
        ),
        (
            {"json": {"session_id": "not-an-object-id", "image": "frame"}},
            "Invalid session_id.",
        ),
        (
            {"json": {"session_id": str(ObjectId())}},
            "A nonempty image is required.",
        ),
        (
            {"json": {"session_id": str(ObjectId()), "image": ""}},
            "A nonempty image is required.",
        ),
        (
            {"json": {"session_id": str(ObjectId()), "image": 42}},
            "A nonempty image is required.",
        ),
    ],
)
def test_frame_rejects_invalid_requests(client, db, request_args, error):
    """Malformed frame requests return 400 without contacting the ML client."""
    with patch("app.requests.post") as post:
        response = client.post("/api/frame", **request_args)

    assert response.status_code == 400
    assert response.get_json() == {"error": error}
    post.assert_not_called()
    assert db.events.count_documents({}) == 0


def test_frame_returns_not_found_for_unknown_session(client):
    """A valid but unknown session ID returns 404 before contacting ML."""
    with patch("app.requests.post") as post:
        response = client.post(
            "/api/frame",
            json={"session_id": str(ObjectId()), "image": "frame"},
        )

    assert response.status_code == 404
    assert response.get_json() == {"error": "Session not found."}
    post.assert_not_called()


def test_frame_rejects_completed_session(client, db):
    """A completed session returns 409 and is not forwarded to ML."""
    session_id = create_active_session(client)
    db.sessions.update_one(
        {"_id": ObjectId(session_id)},
        {"$set": {"ended_at": datetime.now(timezone.utc)}},
    )

    with patch("app.requests.post") as post:
        response = client.post(
            "/api/frame", json={"session_id": session_id, "image": "frame"}
        )

    assert response.status_code == 409
    assert response.get_json() == {"error": "Session has already ended."}
    post.assert_not_called()


def test_frame_handles_session_lookup_failure(client, db):
    """A MongoDB lookup failure returns 503 without contacting the ML client."""
    session_id = str(ObjectId())
    with patch.object(
        db.sessions,
        "find_one",
        side_effect=PyMongoError("private database detail"),
    ), patch("app.requests.post") as post:
        response = client.post(
            "/api/frame", json={"session_id": session_id, "image": "frame"}
        )

    assert response.status_code == 503
    assert response.get_json() == {"error": "Could not load session."}
    assert "private database detail" not in response.get_data(as_text=True)
    post.assert_not_called()


@pytest.mark.parametrize(
    ("exception_type", "status", "error"),
    [
        (requests.Timeout, 504, "ML client timed out."),
        (requests.ConnectionError, 503, "ML client is unavailable."),
        (requests.RequestException, 502, "ML client request failed."),
    ],
)
def test_frame_handles_ml_request_failures(client, exception_type, status, error):
    """ML transport failures return safe errors with the mapped status codes."""
    session_id = create_active_session(client)
    with patch(
        "app.requests.post",
        side_effect=exception_type("private upstream detail"),
    ) as post:
        response = client.post(
            "/api/frame", json={"session_id": session_id, "image": "frame"}
        )

    assert response.status_code == status
    assert response.get_json() == {"error": error}
    assert "private upstream detail" not in response.get_data(as_text=True)
    post.assert_called_once()


@pytest.mark.parametrize(
    ("upstream_status", "status", "error"),
    [
        (400, 400, "ML client rejected the frame."),
        (404, 502, "ML client request failed."),
        (500, 502, "ML client request failed."),
        (503, 502, "ML client request failed."),
    ],
)
def test_frame_maps_upstream_http_errors(client, upstream_status, status, error):
    """Upstream HTTP statuses map to the frame endpoint's documented errors."""
    session_id = create_active_session(client)
    upstream_response = Mock(status_code=upstream_status, ok=False)

    with patch("app.requests.post", return_value=upstream_response):
        response = client.post(
            "/api/frame", json={"session_id": session_id, "image": "frame"}
        )

    assert response.status_code == status
    assert response.get_json() == {"error": error}


@pytest.mark.parametrize(
    "upstream_json",
    [[], "not an object", None, 42, True],
)
def test_frame_rejects_non_object_ml_json(client, upstream_json):
    """JSON responses that are not objects return a safe 502 error."""
    session_id = create_active_session(client)
    upstream_response = Mock(status_code=200, ok=True)
    upstream_response.json.return_value = upstream_json

    with patch("app.requests.post", return_value=upstream_response):
        response = client.post(
            "/api/frame", json={"session_id": session_id, "image": "frame"}
        )

    assert response.status_code == 502
    assert response.get_json() == {"error": "ML client returned an invalid response."}


def test_frame_rejects_invalid_ml_json(client):
    """An ML response that cannot be decoded as JSON returns 502."""
    session_id = create_active_session(client)
    upstream_response = Mock(status_code=200, ok=True)
    upstream_response.json.side_effect = ValueError("private response detail")

    with patch("app.requests.post", return_value=upstream_response):
        response = client.post(
            "/api/frame", json={"session_id": session_id, "image": "frame"}
        )

    assert response.status_code == 502
    assert response.get_json() == {"error": "ML client returned an invalid response."}
    assert "private response detail" not in response.get_data(as_text=True)


def test_frame_uses_custom_ml_client_url_from_factory_config(db):
    """A factory-configured URL is used and trailing slashes are removed."""
    configured_application = create_app(
        {
            "TESTING": True,
            "HISTORY_DB": db,
            "ML_CLIENT_URL": "http://custom-ml.test:5001///",
        }
    )
    client = configured_application.test_client()
    session_id = create_active_session(client)
    upstream_response = Mock(status_code=200, ok=True)
    upstream_response.json.return_value = {"left": {"degree": None}}

    with patch("app.requests.post", return_value=upstream_response) as post:
        response = client.post(
            "/api/frame", json={"session_id": session_id, "image": "frame"}
        )

    assert response.status_code == 200
    post.assert_called_once_with(
        "http://custom-ml.test:5001/analyze",
        json={
            "session_id": session_id,
            "image": "frame",
            "key": "Bb",
            "scale": "minor",
        },
        timeout=10,
    )
