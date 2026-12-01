"""Populate Gesture Piano's history with demo sessions."""

import argparse
import os
from datetime import datetime, timedelta, timezone

from bson import ObjectId
from pymongo import MongoClient

from music import chord_for

SEED_TAG = "gesture-piano-demo-v1"
DEMO_SESSIONS = (
    ("00000000000000000000d001", "C", "major", 0),
    ("00000000000000000000d002", "Bb", "minor", 2),
)
DEMO_START = datetime(2026, 11, 24, 18, tzinfo=timezone.utc)


def seed_history(db):
    """Upsert demo sessions and events using deterministic IDs."""
    for index, (demo_id, key, scale, dropouts) in enumerate(DEMO_SESSIONS):
        session_id = ObjectId(demo_id)
        started_at = DEMO_START + timedelta(minutes=index * 5)

        db.sessions.update_one(
            {"_id": session_id, "seed_tag": SEED_TAG},
            {
                "$set": {
                    "started_at": started_at,
                    "ended_at": started_at + timedelta(seconds=12),
                    "key": key,
                    "scale": scale,
                    "dropouts": dropouts,
                }
            },
            upsert=True,
        )

        for offset, degree in ((1, 1), (4, 4), (7, 5), (10, None)):
            chord = (
                chord_for(key, scale, degree)
                if degree is not None
                else {"name": None, "notes": []}
            )
            db.events.update_one(
                {"_id": f"{demo_id}-{offset}", "seed_tag": SEED_TAG},
                {
                    "$set": {
                        "session_id": demo_id,
                        "t": started_at + timedelta(seconds=offset),
                        "hand": "left",
                        "type": "chord" if degree is not None else "stop",
                        "degree": degree,
                        "name": chord["name"],
                        "notes": chord["notes"],
                    }
                },
                upsert=True,
            )


def clear_history(db):
    """Remove the sessions and events created by this script."""
    db.events.delete_many({"seed_tag": SEED_TAG})
    db.sessions.delete_many({"seed_tag": SEED_TAG})


def main(argv=None):
    """Run the seed or clear command against the configured database."""
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--clear", action="store_true", help="Remove demo history.")
    args = parser.parse_args(argv)

    uri = os.environ.get("MONGO_URI", "mongodb://localhost:27017")
    db_name = os.environ.get("MONGO_DBNAME", "gesture_piano")

    with MongoClient(uri, serverSelectionTimeoutMS=3000) as client:
        if args.clear:
            clear_history(client[db_name])
            print("Cleared demo history.")
        else:
            seed_history(client[db_name])
            print("Loaded demo history.")


if __name__ == "__main__":
    main()
