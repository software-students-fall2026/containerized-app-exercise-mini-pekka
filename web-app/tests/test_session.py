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


def mark_session_completed(db, session_id, dropouts, ended_at):
    """Persist a completion directly for idempotency and race-condition tests."""
    db.sessions.update_one(
        {"_id": ObjectId(session_id)},
        {"$set": {"ended_at": ended_at, "dropouts": dropouts}},
    )
    return db.sessions.find_one({"_id": ObjectId(session_id)})


@pytest.mark.parametrize("dropouts", [3, 0])
def test_stop_session_persists_ml_completion(client, db, dropouts):
    """Successful stop persists ML dropouts and returns the completion data."""
    session_id = create_active_session(client)
    session_before = db.sessions.find_one({"_id": ObjectId(session_id)})
    client.application.config["ML_CLIENT_URL"] = "http://ml-client.test:5001/"
    upstream_response = Mock(status_code=200, ok=True)
    upstream_response.json.return_value = {"dropouts": dropouts}

    with patch("app.requests.post", return_value=upstream_response) as post:
        response = client.post("/api/session/stop", json={"session_id": session_id})

    assert response.status_code == 200
    data = response.get_json()
    assert data["ok"] is True
    assert data["session_id"] == session_id
    assert data["dropouts"] == dropouts

    persisted = db.sessions.find_one({"_id": ObjectId(session_id)})
    assert persisted["key"] == session_before["key"]
    assert persisted["scale"] == session_before["scale"]
    assert persisted["started_at"] == session_before["started_at"]
    assert persisted["dropouts"] == dropouts
    assert isinstance(persisted["ended_at"], datetime)

    response_time = datetime.fromisoformat(data["ended_at"])
    persisted_time = utc_datetime(persisted["ended_at"])
    assert response_time.tzinfo is not None
    assert response_time.utcoffset() == timedelta(0)
    assert abs((response_time - persisted_time).total_seconds()) < 0.001

    post.assert_called_once_with(
        "http://ml-client.test:5001/session/stop",
        json={"session_id": session_id},
        timeout=app_module.ML_CLIENT_TIMEOUT,
    )


@pytest.mark.parametrize(
    ("request_args", "status", "error"),
    [
        ({}, 400, "Request body must be a JSON object."),
        (
            {"data": "{", "content_type": "application/json"},
            400,
            "Request body must be a JSON object.",
        ),
        (
            {"json": []},
            400,
            "Request body must be a JSON object.",
        ),
        (
            {"data": "null", "content_type": "application/json"},
            400,
            "Request body must be a JSON object.",
        ),
        ({"json": {}}, 400, "A nonempty session_id is required."),
        (
            {"json": {"session_id": ""}},
            400,
            "A nonempty session_id is required.",
        ),
        (
            {"json": {"session_id": "   "}},
            400,
            "A nonempty session_id is required.",
        ),
        (
            {"json": {"session_id": 42}},
            400,
            "A nonempty session_id is required.",
        ),
        (
            {"json": {"session_id": "not-an-object-id"}},
            400,
            "Invalid session_id.",
        ),
    ],
)
def test_stop_session_rejects_invalid_requests(client, db, request_args, status, error):
    """Invalid stop request bodies are rejected without contacting ML."""
    with patch("app.requests.post") as post:
        response = client.post("/api/session/stop", **request_args)

    assert response.status_code == status
    assert response.get_json() == {"error": error}
    post.assert_not_called()
    assert db.sessions.count_documents({}) == 0


def test_stop_session_returns_not_found_for_unknown_id(client):
    """An unknown valid ObjectId returns 404 without contacting ML."""
    with patch("app.requests.post") as post:
        response = client.post(
            "/api/session/stop", json={"session_id": str(ObjectId())}
        )

    assert response.status_code == 404
    assert response.get_json() == {"error": "Session not found."}
    post.assert_not_called()


def test_stop_session_handles_lookup_failure(client, db):
    """A session lookup failure returns 503 without contacting ML."""
    session_id = str(ObjectId())
    with patch.object(
        db.sessions,
        "find_one",
        side_effect=PyMongoError("private database detail"),
    ), patch("app.requests.post") as post:
        response = client.post("/api/session/stop", json={"session_id": session_id})

    assert response.status_code == 503
    assert response.get_json() == {"error": "Could not load session."}
    assert "private database detail" not in response.get_data(as_text=True)
    post.assert_not_called()


def test_stop_session_repeats_existing_completion_without_ml(client, db):
    """A repeated stop returns the persisted completion without modifying it."""
    session_id = create_active_session(client)
    completed_at = datetime(2026, 12, 1, 18, 30, 45, 123000, tzinfo=timezone.utc)
    stored_session = mark_session_completed(
        db, session_id, dropouts=7, ended_at=completed_at
    )

    with patch("app.requests.post") as post:
        response = client.post("/api/session/stop", json={"session_id": session_id})

    assert response.status_code == 200
    assert response.get_json() == {
        "ok": True,
        "session_id": session_id,
        "dropouts": 7,
        "ended_at": utc_datetime(stored_session["ended_at"]).isoformat(),
    }
    assert db.sessions.find_one({"_id": ObjectId(session_id)}) == stored_session
    post.assert_not_called()


@pytest.mark.parametrize(
    "ml_result",
    [
        {},
        {"dropouts": -1},
        {"dropouts": True},
        {"dropouts": False},
        {"dropouts": 1.0},
        {"dropouts": "3"},
        {"dropouts": None},
    ],
)
def test_stop_session_rejects_invalid_dropout_counts(client, db, ml_result):
    """Missing or nonnegative-integer violations do not complete the session."""
    session_id = create_active_session(client)
    upstream_response = Mock(status_code=200, ok=True)
    upstream_response.json.return_value = ml_result

    with patch("app.requests.post", return_value=upstream_response):
        response = client.post("/api/session/stop", json={"session_id": session_id})

    assert response.status_code == 502
    assert response.get_json() == {
        "error": "ML client returned an invalid dropout count."
    }
    assert db.sessions.find_one({"_id": ObjectId(session_id)})["ended_at"] is None


@pytest.mark.parametrize(
    ("exception_type", "status", "error"),
    [
        (
            requests.Timeout,
            504,
            "ML client timed out.",
        ),
        (
            requests.ConnectionError,
            503,
            "ML client is unavailable.",
        ),
        (
            requests.RequestException,
            502,
            "ML client request failed.",
        ),
    ],
)
def test_stop_session_handles_ml_request_failures(
    client, db, exception_type, status, error
):
    """Transport failures return safe errors without completing the session."""
    session_id = create_active_session(client)
    with patch(
        "app.requests.post",
        side_effect=exception_type("private upstream detail"),
    ):
        response = client.post("/api/session/stop", json={"session_id": session_id})

    assert response.status_code == status
    assert response.get_json() == {"error": error}
    assert "private upstream detail" not in response.get_data(as_text=True)
    assert db.sessions.find_one({"_id": ObjectId(session_id)})["ended_at"] is None


@pytest.mark.parametrize(
    ("upstream_status", "status", "error"),
    [
        (400, 400, "ML client rejected the session stop."),
        (500, 502, "ML client request failed."),
    ],
)
def test_stop_session_handles_upstream_http_errors(
    client, db, upstream_status, status, error
):
    """Upstream HTTP errors do not finalize the MongoDB session."""
    session_id = create_active_session(client)
    upstream_response = Mock(status_code=upstream_status, ok=False)

    with patch("app.requests.post", return_value=upstream_response):
        response = client.post("/api/session/stop", json={"session_id": session_id})

    assert response.status_code == status
    assert response.get_json() == {"error": error}
    assert db.sessions.find_one({"_id": ObjectId(session_id)})["ended_at"] is None


def test_stop_session_handles_invalid_upstream_json(client, db):
    """An invalid ML JSON response returns 502 without finalizing the session."""
    session_id = create_active_session(client)
    upstream_response = Mock(status_code=200, ok=True)
    upstream_response.json.side_effect = ValueError("private JSON detail")

    with patch("app.requests.post", return_value=upstream_response):
        response = client.post("/api/session/stop", json={"session_id": session_id})

    assert response.status_code == 502
    assert response.get_json() == {"error": "ML client returned an invalid response."}
    assert "private JSON detail" not in response.get_data(as_text=True)
    assert db.sessions.find_one({"_id": ObjectId(session_id)})["ended_at"] is None


@pytest.mark.parametrize("ml_result", [[], "dropouts", None, 3])
def test_stop_session_handles_unexpected_upstream_json(client, db, ml_result):
    """Non-object ML JSON responses return 502 and leave the session active."""
    session_id = create_active_session(client)
    upstream_response = Mock(status_code=200, ok=True)
    upstream_response.json.return_value = ml_result

    with patch("app.requests.post", return_value=upstream_response):
        response = client.post("/api/session/stop", json={"session_id": session_id})

    assert response.status_code == 502
    assert response.get_json() == {"error": "ML client returned an invalid response."}
    assert db.sessions.find_one({"_id": ObjectId(session_id)})["ended_at"] is None


def test_stop_session_handles_update_failure(client, db):
    """A MongoDB update failure returns 503 and leaves the session incomplete."""
    session_id = create_active_session(client)
    upstream_response = Mock(status_code=200, ok=True)
    upstream_response.json.return_value = {"dropouts": 3}

    with patch("app.requests.post", return_value=upstream_response), patch.object(
        db.sessions,
        "update_one",
        side_effect=PyMongoError("private update detail"),
    ):
        response = client.post("/api/session/stop", json={"session_id": session_id})

    assert response.status_code == 503
    assert response.get_json() == {"error": "Could not complete session."}
    assert "private update detail" not in response.get_data(as_text=True)
    assert db.sessions.find_one({"_id": ObjectId(session_id)})["ended_at"] is None


def test_stop_session_returns_other_request_completion(client, db):
    """A concurrent completion is returned without replacing its values."""
    session_id = create_active_session(client)
    other_ended_at = datetime(2026, 12, 1, 18, 35, 10, 456000, tzinfo=timezone.utc)
    other_dropouts = 9
    upstream_response = Mock(status_code=200, ok=True)
    upstream_response.json.return_value = {"dropouts": 3}
    original_update_one = db.sessions.update_one

    def complete_before_update(query, _update):
        assert query == {"_id": ObjectId(session_id), "ended_at": None}
        original_update_one(
            {"_id": ObjectId(session_id)},
            {"$set": {"ended_at": other_ended_at, "dropouts": other_dropouts}},
        )
        return original_update_one(query, _update)

    with patch("app.requests.post", return_value=upstream_response), patch.object(
        db.sessions, "update_one", side_effect=complete_before_update
    ) as update_one:
        response = client.post("/api/session/stop", json={"session_id": session_id})

    persisted = db.sessions.find_one({"_id": ObjectId(session_id)})
    assert response.status_code == 200
    assert response.get_json()["dropouts"] == other_dropouts
    assert (
        response.get_json()["ended_at"]
        == utc_datetime(persisted["ended_at"]).isoformat()
    )
    assert persisted["dropouts"] == other_dropouts
    update_one.assert_called_once()


def test_stop_session_returns_not_found_if_session_disappears(client, db):
    """A session deleted before conditional update is reported as not found."""
    session_id = create_active_session(client)
    upstream_response = Mock(status_code=200, ok=True)
    upstream_response.json.return_value = {"dropouts": 3}

    def delete_before_update(query, update):
        assert query == {"_id": ObjectId(session_id), "ended_at": None}
        assert set(update["$set"]) == {"ended_at", "dropouts"}
        db.sessions.delete_one({"_id": ObjectId(session_id)})
        return Mock(matched_count=0, modified_count=0)

    with patch("app.requests.post", return_value=upstream_response), patch.object(
        db.sessions, "update_one", side_effect=delete_before_update
    ):
        response = client.post("/api/session/stop", json={"session_id": session_id})

    assert response.status_code == 404
    assert response.get_json() == {"error": "Session not found."}


def test_stop_session_reports_unmatched_update_for_active_session(client, db):
    """An unsuccessful conditional update with no completion returns 503."""
    session_id = create_active_session(client)
    upstream_response = Mock(status_code=200, ok=True)
    upstream_response.json.return_value = {"dropouts": 3}

    with patch("app.requests.post", return_value=upstream_response), patch.object(
        db.sessions,
        "update_one",
        return_value=Mock(matched_count=0, modified_count=0),
    ):
        response = client.post("/api/session/stop", json={"session_id": session_id})

    assert response.status_code == 503
    assert response.get_json() == {"error": "Could not complete session."}
    assert db.sessions.find_one({"_id": ObjectId(session_id)})["ended_at"] is None


def test_stop_session_handles_failure_to_reload_after_unmatched_update(client, db):
    """A failed reload after an unmatched update returns a database error."""
    session_id = create_active_session(client)
    stored_session = db.sessions.find_one({"_id": ObjectId(session_id)})
    original_find_one = db.sessions.find_one
    upstream_response = Mock(status_code=200, ok=True)
    upstream_response.json.return_value = {"dropouts": 3}

    with patch("app.requests.post", return_value=upstream_response), patch.object(
        db.sessions,
        "update_one",
        return_value=Mock(matched_count=0, modified_count=0),
    ), patch.object(
        db.sessions,
        "find_one",
        side_effect=[
            stored_session,
            PyMongoError("private reload detail"),
        ],
    ):
        response = client.post("/api/session/stop", json={"session_id": session_id})

    assert response.status_code == 503
    assert response.get_json() == {"error": "Could not complete session."}
    assert "private reload detail" not in response.get_data(as_text=True)
    assert original_find_one({"_id": ObjectId(session_id)})["ended_at"] is None


def test_stop_session_normalizes_naive_utc_completion_timestamp(client, db):
    """Repeated-stop responses mark naive MongoDB UTC timestamps as UTC."""
    session_id = create_active_session(client)
    naive_ended_at = datetime(2026, 12, 1, 18, 40, 0, 123000)
    stored_session = mark_session_completed(
        db, session_id, dropouts=2, ended_at=naive_ended_at
    )

    with patch("app.requests.post") as post:
        response = client.post("/api/session/stop", json={"session_id": session_id})

    assert response.status_code == 200
    ended_at = datetime.fromisoformat(response.get_json()["ended_at"])
    assert ended_at.tzinfo is not None
    assert ended_at.utcoffset() == timedelta(0)
    assert ended_at == naive_ended_at.replace(tzinfo=timezone.utc)
    assert stored_session["ended_at"].tzinfo is None
    post.assert_not_called()
