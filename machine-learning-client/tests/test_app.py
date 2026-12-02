"""Tests for the ML client API. MediaPipe is faked, so no camera or model is needed."""

# pylint: disable=redefined-outer-name

import base64

import pytest

import app as app_module
import hands

IMAGE = base64.b64encode(b"fake jpeg").decode()
EM = (0, 1, 1, 1, 0)  # degree 3, Em in C major
FIST = (0, 0, 0, 0, 0)


@pytest.fixture
def show(monkeypatch, make_hand):
    """Call show(fingers) to set what the fake camera sees. None means no hands."""

    def _show(fingers, label="Left"):
        found = (
            [] if fingers is None else [{"label": label, "points": make_hand(fingers)}]
        )
        monkeypatch.setattr(hands, "find_hands", lambda _jpeg: (found, 1.0))

    return _show


def post_frame(client, session_id="s1", **overrides):
    """Send one frame to /analyze."""
    body = {"session_id": session_id, "image": IMAGE, "key": "C", "scale": "major"}
    body.update(overrides)
    return client.post("/analyze", json=body)


def hold(client, clock, show, fingers, session_id="s1"):
    """Show a pose long enough for it to count and return the last response."""
    show(fingers)
    post_frame(client, session_id)
    clock.advance(150)
    return post_frame(client, session_id).get_json()


def test_health(client):
    """The health check answers."""
    assert client.get("/health").get_json() == {"ok": True}


def test_missing_fields(client):
    """A frame without a session or image is rejected."""
    response = client.post("/analyze", json={})
    assert response.status_code == 400
    assert "required" in response.get_json()["error"]


def test_not_json(client):
    """A body that isn't JSON is rejected too."""
    assert client.post("/analyze", data="hello").status_code == 400


@pytest.mark.parametrize(
    "overrides",
    [
        {"key": "H"},
        {"scale": "lydian"},
        {"image": "not base64!"},
        {"chord_hand": "Middle"},
    ],
)
def test_bad_input(client, overrides):
    """Unknown keys, scales or chord hands, and broken base64, get a 400."""
    assert post_frame(client, **overrides).status_code == 400


def test_bad_image(client, monkeypatch):
    """An image that can't be decoded gets a 400 with the reason."""

    def broken(_jpeg):
        raise ValueError("couldn't decode the image")

    monkeypatch.setattr(hands, "find_hands", broken)
    response = post_frame(client)
    assert response.status_code == 400
    assert response.get_json()["error"] == "couldn't decode the image"


def test_no_hands(client, show, db):
    """With no hands in frame nothing plays and nothing is saved."""
    show(None)
    data = post_frame(client).get_json()
    assert data["hand_found"] is False
    assert data["fingers"] is None
    assert data["left"] == {"degree": None, "chord": None, "notes": [], "stable": False}
    assert db.events.count_documents({}) == 0


def test_right_hand_is_ignored(client, show):
    """Only the left hand picks chords, but every hand comes back for the overlay."""
    show(EM, label="Right")
    data = post_frame(client).get_json()
    assert data["hand_found"] is False
    assert len(data["hands"]) == 1


def test_pose_must_be_held(client, show):
    """A new pose doesn't play on its first frame."""
    show(EM)
    data = post_frame(client).get_json()
    assert data["fingers"] == list(EM)
    assert data["left"]["degree"] is None


def test_held_pose_plays_and_saves_event(client, clock, show, db):
    """Holding a pose plays its chord and saves one event."""
    data = hold(client, clock, show, EM)
    assert data["left"] == {
        "degree": 3,
        "chord": "Em",
        "notes": ["E4", "G4", "B4"],
        "stable": True,
    }
    event = db.events.find_one()
    assert event["session_id"] == "s1"
    assert event["hand"] == "left"
    assert (event["type"], event["degree"], event["name"]) == ("chord", 3, "Em")
    assert event["notes"] == ["E4", "G4", "B4"]


def test_same_chord_saves_once(client, clock, show, db):
    """Holding the same chord doesn't save an event every frame."""
    hold(client, clock, show, EM)
    clock.advance(500)
    post_frame(client)
    assert db.events.count_documents({}) == 1


def test_fist_saves_stop(client, clock, show, db):
    """A held fist silences the chord and saves a stop."""
    hold(client, clock, show, EM)
    data = hold(client, clock, show, FIST)
    assert data["left"]["degree"] is None
    assert data["left"]["stable"] is True
    assert [e["type"] for e in db.events.find()] == ["chord", "stop"]


def test_hand_gone_too_long_goes_silent(client, clock, show, db):
    """If the hand leaves for longer than the dropout window, the music stops."""
    hold(client, clock, show, EM)
    show(None)
    post_frame(client)
    clock.advance(400)
    data = post_frame(client).get_json()
    assert data["left"]["degree"] is None
    assert db.events.find_one({"type": "stop"}) is not None


def test_session_stop_returns_dropouts(client, clock, show, db):
    """A brief tracking dropout is counted and returned when the session stops."""
    hold(client, clock, show, EM)
    show(None)
    clock.advance(100)
    post_frame(client)
    show(EM)
    clock.advance(100)
    post_frame(client)
    response = client.post("/session/stop", json={"session_id": "s1"})
    assert response.get_json() == {"dropouts": 1}
    assert [e["type"] for e in db.events.find()] == ["chord", "stop"]


def test_stop_unknown_session(client):
    """Stopping a session the client never saw is harmless."""
    response = client.post("/session/stop", json={"session_id": "nope"})
    assert response.get_json() == {"dropouts": 0}


def test_stop_before_any_chord_saves_nothing(client, show, db):
    """No stop event if nothing ever played."""
    show(None)
    post_frame(client)
    client.post("/session/stop", json={"session_id": "s1"})
    assert db.events.count_documents({}) == 0


def test_sessions_are_separate(client, clock, show):
    """Each session has its own tracker."""
    hold(client, clock, show, EM, session_id="s1")
    data = post_frame(client, session_id="s2").get_json()
    assert data["left"]["degree"] is None


def test_minor_key(client, clock, show):
    """Key and scale from the request pick the chord."""
    show((0, 1, 0, 0, 0))
    post_frame(client, key="A", scale="minor")
    clock.advance(150)
    data = post_frame(client, key="A", scale="minor").get_json()
    assert data["left"]["chord"] == "Am"


def test_get_db_uses_env(monkeypatch):
    """The database name comes from MONGO_DBNAME."""
    monkeypatch.setenv("MONGO_DBNAME", "piano_test")
    assert app_module.get_db().name == "piano_test"


def test_create_app_without_db():
    """Without a db passed in, the app sets up its own (pymongo connects lazily)."""
    assert app_module.create_app().name == "app"


def test_monotonic_ms_moves_forward():
    """The real clock never goes backwards."""
    first = app_module.monotonic_ms()
    assert app_module.monotonic_ms() >= first



def test_right_chord_hand(client, clock, show):
    """With chord_hand Right, the right hand plays chords."""
    show(EM, label="Right")
    post_frame(client, chord_hand="Right")
    clock.advance(150)
    data = post_frame(client, chord_hand="Right").get_json()
    assert data["hand_found"] is True
    assert data["left"]["chord"] == "Em"


def test_left_hand_ignored_when_chords_are_right(client, show):
    """With chord_hand Right, the left hand doesn't play chords."""
    show(EM, label="Left")
    data = post_frame(client, chord_hand="Right").get_json()
    assert data["hand_found"] is False