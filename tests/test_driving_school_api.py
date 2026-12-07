"""Tests for the driving_school_api Flask app, using Flask's test client."""
import pytest

from driving_school_api.app import create_app


@pytest.fixture
def client():
    app = create_app()
    app.config["TESTING"] = True
    return app.test_client()


def _instructor(client, licence="LIC-001"):
    resp = client.post("/instructors", json={"name": "Ali Raza",
                                             "licence_number": licence})
    assert resp.status_code == 201, resp.get_json()
    return resp.get_json()


def _student(client, required=2):
    resp = client.post("/students", json={"name": "Usman Wajid",
                                          "required_lessons": required})
    assert resp.status_code == 201, resp.get_json()
    return resp.get_json()


def _lesson(client, instructor_id, student_id, **overrides):
    payload = {"instructor_id": instructor_id, "student_id": student_id,
               "date": "2026-12-20", "start_time": "10:00", "duration_minutes": 60}
    payload.update(overrides)
    return client.post("/lessons", json=payload)


def test_create_instructor_and_student(client):
    instructor, student = _instructor(client), _student(client)
    assert instructor["transmission"] == "both"
    assert student["required_lessons"] == 2
    assert client.get(f"/instructors/{instructor['id']}").status_code == 200
    assert client.get(f"/students/{student['id']}").status_code == 200


def test_instructor_validation_and_duplicate_licence(client):
    _instructor(client)
    assert client.post("/instructors", json={"name": "X", "licence_number": "LIC-001"}).status_code == 409
    assert client.post("/instructors", json={"name": "", "licence_number": "L2"}).status_code == 400
    assert client.post("/instructors", json={"name": "X"}).status_code == 400
    assert client.post("/instructors", json={"name": "X", "licence_number": "L2",
                                             "transmission": "rocket"}).status_code == 400


def test_student_validation(client):
    assert client.post("/students", json={"name": " "}).status_code == 400
    assert client.post("/students", json={"name": "U", "required_lessons": 0}).status_code == 400
    assert client.get("/students/99").status_code == 404
    assert client.get("/instructors/99").status_code == 404


def test_book_lesson(client):
    lesson = _lesson(client, _instructor(client)["id"], _student(client)["id"])
    assert lesson.status_code == 201
    assert lesson.get_json()["status"] == "scheduled"


def test_instructor_slot_conflict_409(client):
    iid, sid = _instructor(client)["id"], _student(client)["id"]
    other_student = client.post("/students", json={"name": "Hamza"}).get_json()
    assert _lesson(client, iid, sid).status_code == 201
    clash = _lesson(client, iid, other_student["id"], start_time="10:30")
    assert clash.status_code == 409


def test_student_slot_conflict_409(client):
    iid, sid = _instructor(client)["id"], _student(client)["id"]
    other_instructor = _instructor(client, licence="LIC-002")
    assert _lesson(client, iid, sid).status_code == 201
    assert _lesson(client, other_instructor["id"], sid, start_time="10:59").status_code == 409


def test_back_to_back_and_other_day_ok(client):
    iid, sid = _instructor(client)["id"], _student(client)["id"]
    assert _lesson(client, iid, sid).status_code == 201
    assert _lesson(client, iid, sid, start_time="11:00").status_code == 201
    assert _lesson(client, iid, sid, date="2026-12-21", start_time="10:30").status_code == 201


def test_lesson_validation(client):
    iid, sid = _instructor(client)["id"], _student(client)["id"]
    assert _lesson(client, iid, sid, date="2026-13-01").status_code == 400
    assert _lesson(client, iid, sid, start_time="25:00").status_code == 400
    assert _lesson(client, iid, sid, duration_minutes=5).status_code == 400
    assert _lesson(client, 99, sid).status_code == 404
    assert _lesson(client, iid, 99).status_code == 404


def test_complete_and_progress(client):
    iid, student = _instructor(client)["id"], _student(client, required=2)
    lesson = _lesson(client, iid, student["id"]).get_json()
    done = client.post(f"/lessons/{lesson['id']}/complete").get_json()
    assert done["status"] == "completed"
    progress = client.get(f"/students/{student['id']}/progress").get_json()
    assert progress == {"student_id": student["id"], "completed_lessons": 1,
                        "required_lessons": 2, "remaining_lessons": 1,
                        "percent_complete": 50.0, "ready_for_test": False}


def test_ready_for_test_after_required_lessons(client):
    iid, student = _instructor(client)["id"], _student(client, required=1)
    lesson = _lesson(client, iid, student["id"]).get_json()
    client.post(f"/lessons/{lesson['id']}/complete")
    assert client.get(f"/students/{student['id']}/progress").get_json()["ready_for_test"] is True
    assert client.get("/students/99/progress").status_code == 404


def test_cancel_frees_slot_and_status_guards(client):
    iid, sid = _instructor(client)["id"], _student(client)["id"]
    lesson = _lesson(client, iid, sid).get_json()
    assert client.post(f"/lessons/{lesson['id']}/cancel").get_json()["status"] == "cancelled"
    assert _lesson(client, iid, sid, start_time="10:30").status_code == 201
    assert client.post(f"/lessons/{lesson['id']}/complete").status_code == 409
    assert client.post("/lessons/99/complete").status_code == 404


def test_list_lessons_filters(client):
    iid, sid = _instructor(client)["id"], _student(client)["id"]
    _lesson(client, iid, sid)
    assert len(client.get(f"/lessons?instructor_id={iid}").get_json()) == 1
    assert client.get("/lessons?date=2026-12-21").get_json() == []
    assert client.get("/lessons?student_id=x").status_code == 400
    assert client.get("/lessons/99").status_code == 404
