"""Prepare saved sessions and chord events for the History page."""

PITCH_CLASSES = {"C": 0, "D": 2, "E": 4, "F": 5, "G": 7, "A": 9, "B": 11}


def midi_note(pitch):
    """Convert a recorded pitch such as F#4 or Bb3 to a MIDI note number."""
    accidental = {"#": 1, "b": -1}.get(pitch[1:2], 0)
    octave = int(pitch[2:] if accidental else pitch[1:])
    return (octave + 1) * 12 + PITCH_CLASSES[pitch[0]] + accidental


def session_timeline(events, session_id, start, end):
    """Return chord changes and stops as offsets from the session start."""
    cursor = events.find(
        {
            "session_id": {"$in": [session_id, str(session_id)]},
            "hand": "left",
            "type": {"$in": ["chord", "stop"]},
            "t": {"$gte": start, "$lte": end},
        }
    ).sort("t", 1)

    return [
        {
            "at": (event["t"] - start).total_seconds(),
            "chord": event["name"] or "Silence",
            "notes": [midi_note(pitch) for pitch in event["notes"]],
        }
        for event in cursor
    ]


def load_history(db):
    """Return completed sessions, newest first, with their replay events."""
    sessions = db.sessions.find(
        {"started_at": {"$type": "date"}, "ended_at": {"$type": "date"}}
    ).sort("started_at", -1)

    history = []
    for session in sessions:
        start, end = session["started_at"], session["ended_at"]
        duration = (end - start).total_seconds()
        if duration <= 0:
            continue

        history.append(
            {
                "date": f"{start:%b} {start.day}, {start:%Y %H:%M} UTC",
                "key": f"{session['key']} {session['scale']}",
                "duration": duration,
                "dropouts": session.get("dropouts", 0),
                "events": session_timeline(db.events, session["_id"], start, end),
            }
        )
    return history
