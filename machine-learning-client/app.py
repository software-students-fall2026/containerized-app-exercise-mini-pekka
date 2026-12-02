"""ML client API. The web app sends camera frames here; this finds the hands,
works out the chord, and saves an event to MongoDB whenever it changes.

Routes:
- POST /analyze       {session_id, image (base64 JPEG), key, scale}
- POST /session/stop  {session_id} -> {dropouts}
- GET  /health
"""

import base64
import os
import time
from datetime import datetime, timezone

from flask import Flask, jsonify, request
from pymongo import MongoClient

import hands
import logic
import music

STOP = {"degree": None, "chord": None, "notes": []}


def get_db():
    """Connect to MongoDB with the settings from the environment."""
    client = MongoClient(os.environ.get("MONGO_URI", "mongodb://localhost:27017"))
    return client[os.environ.get("MONGO_DBNAME", "gesture_piano")]


def monotonic_ms():
    """Current time in ms. Only the differences matter, for the hold/dropout timers."""
    return time.monotonic() * 1000


def read_frame(data):
    """Check an /analyze request body. Returns (session_id, jpeg, key, scale).

    Raises ValueError with a message for the response if something is wrong.
    """
    session_id = data.get("session_id")
    image = data.get("image")
    key = data.get("key", "C")
    scale = data.get("scale", "major")
    if not session_id or not image:
        raise ValueError("session_id and image are required")
    if key not in music.KEYS or scale not in music.SCALE_STEPS:
        raise ValueError("unknown key or scale")
    return session_id, base64.b64decode(image, validate=True), key, scale


def left_hand_result(tracker, key, scale):
    """The "left" part of the response, for whatever the tracker says is playing."""
    if tracker.degree is None:
        return {**STOP, "stable": tracker.stable}
    chord = music.chord_for(key, scale, tracker.degree)
    return {
        "degree": tracker.degree,
        "chord": chord["name"],
        "notes": chord["notes"],
        "stable": tracker.stable,
    }


def create_app(db=None, clock=monotonic_ms):
    """Build the Flask app. Tests pass in a mongomock db and a fake clock."""
    app = Flask(__name__)
    events = (db if db is not None else get_db())["events"]
    sessions = {}  # session_id -> {"tracker": PoseTracker, "saved": last saved degree}

    def save_event(session_id, left):
        """Save a chord change, or a stop when the music goes silent."""
        events.insert_one(
            {
                "session_id": session_id,
                "t": datetime.now(timezone.utc),
                "hand": "left",
                "type": "stop" if left["degree"] is None else "chord",
                "degree": left["degree"],
                "name": left["chord"],
                "notes": left["notes"],
            }
        )

    @app.post("/analyze")
    def analyze():
        """Run hand tracking on one frame and return what should be playing."""
        try:
            session_id, jpeg, key, scale = read_frame(
                request.get_json(silent=True) or {}
            )
            found, aspect = hands.find_hands(jpeg)
        except ValueError as err:
            return jsonify(error=str(err)), 400

        left_hand = next((h for h in found if h["label"] == "Left"), None)
        fingers = logic.fingers_up(left_hand["points"], aspect) if left_hand else None

        if session_id not in sessions:
            sessions[session_id] = {"tracker": logic.PoseTracker(), "saved": None}
        state = sessions[session_id]
        state["tracker"].update(fingers, clock())
        left = left_hand_result(state["tracker"], key, scale)

        if left["degree"] != state["saved"]:
            save_event(session_id, left)
            state["saved"] = left["degree"]

        right_hand = next(
            (h for h in found if h["label"] == "Right"), None
        )

        right = logic.detect_right_hand(
            right_hand["points"] if right_hand else None,
            aspect,
        )

        right["note"] = (
            music.note_for(key, scale, right["lane"])
            if right["pinching"]
            else None
        )

        return jsonify(
            hand_found=left_hand is not None,
            fingers=fingers,
            left=left,
            right=right,
            hands=found,
        )

    @app.post("/session/stop")
    def stop_session():
        """End a session: save a final stop and return the dropout count."""
        session_id = (request.get_json(silent=True) or {}).get("session_id")
        state = sessions.pop(session_id, None)
        if state is None:
            return jsonify(dropouts=0)
        if state["saved"] is not None:
            save_event(session_id, STOP)
        return jsonify(dropouts=state["tracker"].dropouts)

    @app.get("/health")
    def health():
        """Lets Docker Compose check the service is up."""
        return jsonify(ok=True)

    return app


if __name__ == "__main__":
    create_app().run(host="0.0.0.0", port=5001)
