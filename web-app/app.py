"""Flask web app for Gesture Piano."""

import os
import threading
from datetime import datetime, timezone

import requests
from bson import ObjectId
from flask import Flask, jsonify, render_template, request
from pymongo import MongoClient
from pymongo.errors import PyMongoError

from history_data import load_history

SUPPORTED_KEYS = ("C", "Db", "D", "Eb", "E", "F", "F#", "G", "Ab", "A", "Bb", "B")
SUPPORTED_SCALES = ("major", "minor")
SUPPORTED_CHORD_HANDS = ("Left", "Right")
ML_CLIENT_TIMEOUT = 10
SESSION_LOCK_COUNT = 64


def json_error(message, status):
    """Create a JSON error response."""
    return jsonify(error=message), status


def read_session_id(data):
    """Get a valid session_id out of a JSON request body."""
    if not isinstance(data, dict):
        return None, json_error("Request body must be a JSON object.", 400)

    session_id = data.get("session_id")
    if not isinstance(session_id, str) or not session_id.strip():
        return None, json_error("A nonempty session_id is required.", 400)
    if not ObjectId.is_valid(session_id):
        return None, json_error("Invalid session_id.", 400)
    return session_id, None


def validate_frame_request(data):
    """Validate a frame request without decoding the image."""
    session_id, error = read_session_id(data)
    if error:
        return None, error

    image = data.get("image")
    if not isinstance(image, str) or not image:
        return None, json_error("A nonempty image is required.", 400)

    frame = {"session_id": session_id, "image": image}
    if "chord_hand" in data:
        if data["chord_hand"] not in SUPPORTED_CHORD_HANDS:
            return None, json_error("Unsupported chord hand.", 400)
        frame["chord_hand"] = data["chord_hand"]
    return frame, None


def find_session(db, session_id, logger):
    """Load a session by id, or return a 404/503 error."""
    try:
        session = db.sessions.find_one({"_id": ObjectId(session_id)})
    except PyMongoError:
        logger.exception("Could not load session %s", session_id)
        return None, json_error("Could not load session.", 503)

    if session is None:
        return None, json_error("Session not found.", 404)
    return session, None


def parse_ml_response(response, operation, logger):
    """Validate an ML response and return its JSON object."""
    if response.status_code == 400:
        return None, json_error(f"ML client rejected the {operation}.", 400)
    if not response.ok:
        logger.error("ML client returned HTTP %s", response.status_code)
        return None, json_error("ML client request failed.", 502)

    try:
        result = response.json()
    except ValueError:
        logger.exception("ML client returned invalid JSON")
        return None, json_error("ML client returned an invalid response.", 502)

    if not isinstance(result, dict):
        logger.error("ML client returned an unexpected JSON response type")
        return None, json_error("ML client returned an invalid response.", 502)

    return result, None


def post_ml_request(base_url, endpoint, payload, operation, logger):
    """POST JSON to the ML client and validate its response."""
    try:
        response = requests.post(
            f"{base_url.rstrip('/')}{endpoint}",
            json=payload,
            timeout=ML_CLIENT_TIMEOUT,
        )
    except requests.Timeout:
        logger.exception("ML client timed out during %s", operation)
        return None, json_error("ML client timed out.", 504)
    except requests.ConnectionError:
        logger.exception("Could not connect to ML client during %s", operation)
        return None, json_error("ML client is unavailable.", 503)
    except requests.RequestException:
        logger.exception("ML client request failed during %s", operation)
        return None, json_error("ML client request failed.", 502)

    return parse_ml_response(response, operation, logger)


def session_completion_response(session_id, session):
    """Return a completed session, normalizing its stored timestamp to UTC."""
    ended_at = session["ended_at"]
    if ended_at.tzinfo is None:
        ended_at = ended_at.replace(tzinfo=timezone.utc)
    else:
        ended_at = ended_at.astimezone(timezone.utc)

    return jsonify(
        ok=True,
        session_id=session_id,
        dropouts=session.get("dropouts", 0),
        ended_at=ended_at.isoformat(),
    )


def validate_dropout_count(result):
    """Validate the dropout count returned by the ML service."""
    dropouts = result.get("dropouts")
    if isinstance(dropouts, bool) or not isinstance(dropouts, int) or dropouts < 0:
        return None, json_error("ML client returned an invalid dropout count.", 502)
    return dropouts, None


def persist_session_completion(db, session_id, dropouts, logger):
    """Conditionally complete a session, honoring completion by another request."""
    session_object_id = ObjectId(session_id)
    ended_at = datetime.now(timezone.utc)
    try:
        update_result = db.sessions.update_one(
            {"_id": session_object_id, "ended_at": None},
            {"$set": {"ended_at": ended_at, "dropouts": dropouts}},
        )
        if update_result.matched_count == 1 and update_result.modified_count == 1:
            return session_completion_response(
                session_id, {"ended_at": ended_at, "dropouts": dropouts}
            )
        session = db.sessions.find_one({"_id": session_object_id})
    except PyMongoError:
        logger.exception("Could not persist session completion")
        return json_error("Could not complete session.", 503)

    if session is None:
        return json_error("Session not found.", 404)
    if session.get("ended_at") is not None:
        return session_completion_response(session_id, session)
    return json_error("Could not complete session.", 503)


def handle_session_stop(db, data, ml_client_url, logger):
    """Stop ML tracking and persist the session completion."""
    session_id, error = read_session_id(data)
    if error:
        return error

    session, error = find_session(db, session_id, logger)
    if error:
        return error
    if session.get("ended_at") is not None:
        return session_completion_response(session_id, session)

    result, error = post_ml_request(
        ml_client_url,
        "/session/stop",
        {"session_id": session_id},
        "session stop",
        logger,
    )
    if error:
        return error

    dropouts, error = validate_dropout_count(result)
    if error:
        return error
    return persist_session_completion(db, session_id, dropouts, logger)


def create_app(config=None):
    """Builds the flask app. Pass a `config` to override the settings for the tests."""
    app = Flask(__name__)
    if config:
        app.config.update(config)
    app.config.setdefault(
        "ML_CLIENT_URL",
        os.environ.get("ML_CLIENT_URL", "http://localhost:5001"),
    )

    db = app.config.get("HISTORY_DB")
    if db is None:
        client = MongoClient(
            os.environ.get("MONGO_URI", "mongodb://localhost:27017"),
            serverSelectionTimeoutMS=3000,
        )
        db = client[os.environ.get("MONGO_DBNAME", "gesture_piano")]
    # Fixed stripes bound lock state while serializing requests for each session.
    session_locks = tuple(threading.Lock() for _ in range(SESSION_LOCK_COUNT))

    def session_lock_for(session_id):
        return session_locks[int(session_id, 16) % SESSION_LOCK_COUNT]

    @app.route("/")
    def play():
        """Play page."""
        return render_template("play.html")

    @app.post("/api/session/start")
    def start_session():
        """Create a session using the selected key and scale."""
        data = request.get_json(silent=True)
        if not isinstance(data, dict):
            return json_error("Request body must be a JSON object.", 400)

        key = data.get("key")
        scale = data.get("scale")
        if not isinstance(key, str) or not isinstance(scale, str):
            return json_error("Both key and scale are required.", 400)
        if key not in SUPPORTED_KEYS:
            return json_error("Unsupported key.", 400)
        if scale not in SUPPORTED_SCALES:
            return json_error("Unsupported scale.", 400)

        session = {
            "started_at": datetime.now(timezone.utc),
            "ended_at": None,
            "key": key,
            "scale": scale,
            "dropouts": 0,
        }
        try:
            result = db.sessions.insert_one(session)
        except PyMongoError:
            app.logger.exception("Could not create session")
            return jsonify(error="Could not create session."), 503

        return jsonify(session_id=str(result.inserted_id)), 201

    @app.post("/api/frame")
    def frame():
        """Forward a session frame to the ML client."""
        frame_data, error = validate_frame_request(request.get_json(silent=True))
        if error:
            return error

        with session_lock_for(frame_data["session_id"]):
            session, error = find_session(db, frame_data["session_id"], app.logger)
            if error:
                return error
            if session.get("ended_at") is not None:
                return json_error("Session has already ended.", 409)

            payload = {
                **frame_data,
                "key": session.get("key"),
                "scale": session.get("scale"),
            }
            result, error = post_ml_request(
                app.config["ML_CLIENT_URL"], "/analyze", payload, "frame", app.logger
            )
            if error:
                return error
            return jsonify(result)

    @app.post("/api/session/stop")
    def stop_session():
        """Stop ML tracking and persist session completion."""
        data = request.get_json(silent=True)
        session_id, error = read_session_id(data)
        if error:
            return error

        with session_lock_for(session_id):
            return handle_session_stop(
                db,
                data,
                app.config["ML_CLIENT_URL"],
                app.logger,
            )

    @app.route("/history")
    def history():
        """Show saved sessions and their chord replays."""
        try:
            sessions = load_history(db)
        except PyMongoError:
            app.logger.exception("Could not load session history")
            return (
                render_template("history.html", sessions=[], history_error=True),
                503,
            )
        return render_template("history.html", sessions=sessions, history_error=False)

    return app


if __name__ == "__main__":
    create_app().run(host="0.0.0.0", port=5000)
