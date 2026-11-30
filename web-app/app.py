"""Flask web app for Gesture Piano."""

import os
from datetime import datetime, timezone

from flask import Flask, jsonify, render_template, request
from pymongo import MongoClient
from pymongo.errors import PyMongoError

from history_data import load_history

SUPPORTED_KEYS = ("C", "Db", "D", "Eb", "E", "F", "F#", "G", "Ab", "A", "Bb", "B")
SUPPORTED_SCALES = ("major", "minor")


def create_app(config=None):
    """Builds the flask app. Pass a `config` to override the settings for the tests."""
    app = Flask(__name__)
    if config:
        app.config.update(config)

    db = app.config.get("HISTORY_DB")
    if db is None:
        client = MongoClient(
            os.environ.get("MONGO_URI", "mongodb://localhost:27017"),
            serverSelectionTimeoutMS=3000,
        )
        db = client[os.environ.get("MONGO_DBNAME", "gesture_piano")]

    @app.route("/")
    def play():
        """Play page."""
        return render_template("play.html")

    @app.post("/api/session/start")
    def start_session():
        """Create a session using the selected key and scale."""
        data = request.get_json(silent=True)
        if not isinstance(data, dict):
            return jsonify(error="Request body must be a JSON object."), 400

        key = data.get("key")
        scale = data.get("scale")
        if not isinstance(key, str) or not isinstance(scale, str):
            return jsonify(error="Both key and scale are required."), 400
        if key not in SUPPORTED_KEYS:
            return jsonify(error="Unsupported key."), 400
        if scale not in SUPPORTED_SCALES:
            return jsonify(error="Unsupported scale."), 400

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
