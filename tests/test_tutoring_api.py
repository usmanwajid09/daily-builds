"""Tests for the tutoring_api Flask app, using Flask's test client."""
import pytest

from tutoring_api.app import create_app


@pytest.fixture
def client():
    app = create_app()
    app.config["TESTING"] = True
    return app.test_client()


TUTOR = {
    "name": "Ayesha Khan",
    "subjects": ["Math", "Physics"],
    "hourly_rate": 2000,
}


def _make_tutor(client, **overrides):
    payload = {**TUTOR, **overrides}
    resp = client.post("/tutors", json=payload)
    assert resp.status_code == 201
    return resp.get_json()


def _make_session(client, tutor_id, **overrides):
    payload = {
        "tutor_id": tutor_id,
        "student_name": "Usman Wajid",
        "subject": "Math",
        "date": "2026-12-20",
        "start_time": "15:00",
        "duration_minutes": 60,
    }
    payload.update(overrides)
    resp = client.post("/sessions", json=payload)
    assert resp.status_code == 201, resp.get_json()
    return resp.get_json()


def test_create_tutor_returns_201_with_id(client):
    resp = client.post("/tutors", json=TUTOR)
    assert resp.status_code == 201
    body = resp.get_json()
    assert body["id"] == 1
    assert body["name"] == "Ayesha Khan"
    assert body["subjects"] == ["Math", "Physics"]
    assert body["hourly_rate"] == 2000
    assert body["average_rating"] is None
    assert body["ratings_count"] == 0


def test_create_tutor_rejects_bad_input(client):
    assert client.post("/tutors", json={**TUTOR, "name": "  "}).status_code == 400
    assert client.post("/tutors", json={**TUTOR, "name": 42}).status_code == 400
    assert client.post("/tutors", json={**TUTOR, "subjects": []}).status_code == 400
    assert client.post(
        "/tutors", json={**TUTOR, "subjects": ["Math", ""]}
    ).status_code == 400
    assert client.post(
        "/tutors", json={**TUTOR, "subjects": "Math"}
    ).status_code == 400
    assert client.post("/tutors", json={**TUTOR, "hourly_rate": 0}).status_code == 400
    assert client.post(
        "/tutors", json={**TUTOR, "hourly_rate": -100}
    ).status_code == 400
    assert client.post(
        "/tutors", json={**TUTOR, "hourly_rate": "2000"}
    ).status_code == 400
    assert client.post("/tutors", json="not an object").status_code == 400


def test_get_tutor_404_for_missing_id(client):
    resp = client.get("/tutors/99")
    assert resp.status_code == 404
    assert "error" in resp.get_json()


def test_list_tutors_filters_by_subject(client):
    _make_tutor(client)
    _make_tutor(
        client, name="Bilal Ahmed", subjects=["Chemistry"], hourly_rate=1500
    )
    assert len(client.get("/tutors").get_json()) == 2
    math_tutors = client.get("/tutors?subject=Math").get_json()
    assert len(math_tutors) == 1
    assert math_tutors[0]["name"] == "Ayesha Khan"
    assert client.get("/tutors?subject=Biology").get_json() == []


def test_create_session_returns_201_with_cost_and_scheduled_status(client):
    tutor = _make_tutor(client)
    session = _make_session(client, tutor["id"])
    assert session["id"] == 1
    assert session["status"] == "scheduled"
    assert session["cost"] == 2000  # 2000/hr * 60 min
    assert session["rating"] is None


def test_create_session_cost_scales_with_duration(client):
    tutor = _make_tutor(client)
    session = _make_session(client, tutor["id"], duration_minutes=30)
    assert session["cost"] == 1000.0
    session = _make_session(
        client, tutor["id"], start_time="17:00", duration_minutes=90
    )
    assert session["cost"] == 3000.0


def test_create_session_unknown_tutor_404(client):
    resp = client.post(
        "/sessions",
        json={
            "tutor_id": 99,
            "student_name": "Usman Wajid",
            "subject": "Math",
            "date": "2026-12-20",
            "start_time": "15:00",
            "duration_minutes": 60,
        },
    )
    assert resp.status_code == 404


def test_create_session_rejects_bad_date_time_and_duration(client):
    tutor = _make_tutor(client)
    assert _make_session_bad(client, tutor["id"], date="20/12/2026") == 400
    assert _make_session_bad(client, tutor["id"], date="2026-02-30") == 400
    assert _make_session_bad(client, tutor["id"], start_time="3pm") == 400
    assert _make_session_bad(client, tutor["id"], start_time="25:00") == 400
    assert _make_session_bad(client, tutor["id"], duration_minutes=0) == 400
    assert _make_session_bad(client, tutor["id"], duration_minutes=-30) == 400
    assert _make_session_bad(client, tutor["id"], duration_minutes=45.5) == 400
    assert _make_session_bad(client, tutor["id"], student_name="") == 400


def _make_session_bad(client, tutor_id, **overrides):
    payload = {
        "tutor_id": tutor_id,
        "student_name": "Usman Wajid",
        "subject": "Math",
        "date": "2026-12-20",
        "start_time": "15:00",
        "duration_minutes": 60,
    }
    payload.update(overrides)
    return client.post("/sessions", json=payload).status_code


def test_create_session_rejects_untaught_subject(client):
    tutor = _make_tutor(client)
    resp = client.post(
        "/sessions",
        json={
            "tutor_id": tutor["id"],
            "student_name": "Usman Wajid",
            "subject": "Chemistry",
            "date": "2026-12-20",
            "start_time": "15:00",
            "duration_minutes": 60,
        },
    )
    assert resp.status_code == 400
    assert "does not teach" in resp.get_json()["error"]


def test_create_session_rejects_overlapping_session(client):
    tutor = _make_tutor(client)
    _make_session(client, tutor["id"])  # 15:00-16:00
    # Starts inside the first session.
    resp = client.post(
        "/sessions",
        json={
            "tutor_id": tutor["id"],
            "student_name": "Hamza",
            "subject": "Physics",
            "date": "2026-12-20",
            "start_time": "15:30",
            "duration_minutes": 30,
        },
    )
    assert resp.status_code == 409
    # Ends inside the first session.
    resp = client.post(
        "/sessions",
        json={
            "tutor_id": tutor["id"],
            "student_name": "Hamza",
            "subject": "Physics",
            "date": "2026-12-20",
            "start_time": "14:30",
            "duration_minutes": 60,
        },
    )
    assert resp.status_code == 409
    # Back-to-back at 16:00 is fine, and a different date is fine.
    assert _make_session(
        client, tutor["id"], start_time="16:00"
    )["start_time"] == "16:00"
    assert _make_session(
        client, tutor["id"], date="2026-12-21", start_time="15:00"
    )["date"] == "2026-12-21"


def test_cancelled_session_frees_the_slot(client):
    tutor = _make_tutor(client)
    session = _make_session(client, tutor["id"])
    assert client.post(f"/sessions/{session['id']}/cancel").status_code == 200
    assert _make_session(client, tutor["id"])["id"] == session["id"] + 1


def test_list_sessions_filters_by_tutor_and_get_404(client):
    tutor1 = _make_tutor(client)
    tutor2 = _make_tutor(
        client, name="Bilal Ahmed", subjects=["Chemistry"], hourly_rate=1500
    )
    _make_session(client, tutor1["id"])
    _make_session(
        client,
        tutor2["id"],
        subject="Chemistry",
        start_time="17:00",
    )
    assert len(client.get("/sessions").get_json()) == 2
    filtered = client.get(f"/sessions?tutor_id={tutor1['id']}").get_json()
    assert len(filtered) == 1
    assert filtered[0]["tutor_id"] == tutor1["id"]
    assert client.get("/sessions?tutor_id=abc").status_code == 400
    assert client.get("/sessions/99").status_code == 404


def test_complete_and_cancel_conflicts(client):
    tutor = _make_tutor(client)
    session = _make_session(client, tutor["id"])
    # Completing twice -> 409.
    assert client.post(f"/sessions/{session['id']}/complete").status_code == 200
    assert client.post(f"/sessions/{session['id']}/complete").status_code == 409
    # Cancelling a completed session -> 409.
    assert client.post(f"/sessions/{session['id']}/cancel").status_code == 409
    # Cancelling twice -> 409.
    session2 = _make_session(client, tutor["id"], start_time="17:00")
    assert client.post(f"/sessions/{session2['id']}/cancel").status_code == 200
    assert client.post(f"/sessions/{session2['id']}/cancel").status_code == 409
    # Completing a cancelled session -> 409.
    assert client.post(f"/sessions/{session2['id']}/complete").status_code == 409
    # Unknown session -> 404.
    assert client.post("/sessions/99/complete").status_code == 404
    assert client.post("/sessions/99/cancel").status_code == 404


def test_rate_session_updates_tutor_average(client):
    tutor = _make_tutor(client)
    s1 = _make_session(client, tutor["id"])
    s2 = _make_session(client, tutor["id"], start_time="17:00")
    # Rating a scheduled (not completed) session -> 409.
    assert client.post(f"/sessions/{s1['id']}/rate", json={"rating": 5}).status_code == 409
    client.post(f"/sessions/{s1['id']}/complete")
    client.post(f"/sessions/{s2['id']}/complete")
    resp = client.post(
        f"/sessions/{s1['id']}/rate",
        json={"rating": 5, "comment": "Great lesson!"},
    )
    assert resp.status_code == 200
    assert resp.get_json()["rating"] == 5
    assert resp.get_json()["comment"] == "Great lesson!"
    client.post(f"/sessions/{s2['id']}/rate", json={"rating": 4})
    tutor = client.get(f"/tutors/{tutor['id']}").get_json()
    assert tutor["average_rating"] == 4.5
    assert tutor["ratings_count"] == 2


def test_rate_session_rejects_out_of_range_rating(client):
    tutor = _make_tutor(client)
    session = _make_session(client, tutor["id"])
    client.post(f"/sessions/{session['id']}/complete")
    assert client.post(
        f"/sessions/{session['id']}/rate", json={"rating": 0}
    ).status_code == 400
    assert client.post(
        f"/sessions/{session['id']}/rate", json={"rating": 6}
    ).status_code == 400
    assert client.post(
        f"/sessions/{session['id']}/rate", json={"rating": 4.5}
    ).status_code == 400
    assert client.post(
        f"/sessions/{session['id']}/rate", json={"rating": "5"}
    ).status_code == 400
    assert client.post("/sessions/99/rate", json={"rating": 5}).status_code == 404


def test_tutor_earnings_counts_only_completed_sessions(client):
    tutor = _make_tutor(client)
    s1 = _make_session(client, tutor["id"])  # cost 2000
    s2 = _make_session(client, tutor["id"], start_time="17:00")  # cost 2000
    s3 = _make_session(client, tutor["id"], start_time="19:00")  # cost 2000
    client.post(f"/sessions/{s1['id']}/complete")
    client.post(f"/sessions/{s2['id']}/cancel")
    earnings = client.get(f"/tutors/{tutor['id']}/earnings").get_json()
    assert earnings == {
        "tutor_id": tutor["id"],
        "completed_sessions": 1,
        "total_earnings": 2000,
    }
    client.post(f"/sessions/{s3['id']}/complete")
    earnings = client.get(f"/tutors/{tutor['id']}/earnings").get_json()
    assert earnings["completed_sessions"] == 2
    assert earnings["total_earnings"] == 4000
    assert client.get("/tutors/99/earnings").status_code == 404


def test_unknown_route_returns_404_json(client):
    resp = client.get("/nope")
    assert resp.status_code == 404
    assert "error" in resp.get_json()
