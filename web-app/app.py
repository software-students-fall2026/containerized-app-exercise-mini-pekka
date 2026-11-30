"""Flask web app for Gesture Piano."""

import os

from pymongo import MongoClient
from pymongo.errors import PyMongoError

from history_data import load_history

from flask import Flask, render_template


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
