import os,sys; sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
import pytest
from music_school_api.music_school_api import create_app


@pytest.fixture()
def client():
    c = create_app().test_client()
    c.post("/lessons", json={"title": "Piano Foundations", "teacher": "Sara",
           "room": "Room A", "instrument": "piano", "date": "2026-12-20",
           "start_hour": 10, "duration_hours": 2, "capacity": 6, "price": 40})
    c.post("/lessons", json={"title": "Guitar Basics", "teacher": "Omar",
           "room": "Room B", "instrument": "guitar", "date": "2026-12-20",
           "start_hour": 10, "duration_hours": 1, "capacity": 8, "price": 35})
    return c


def enrol(client, **kw):
    payload = {"lesson_id": 1, "student": "Usman", "age": 21}
    payload.update(kw)
    return client.post("/enrolments", json=payload)


def test_create_and_get_lesson(client):
    lesson = client.get("/lessons/1").get_json()
    assert lesson["capacity"] == 6 and lesson["places_left"] == 6
    assert lesson["level"] == "beginner" and lesson["enrolled"] == 0


def test_lesson_validation(client):
    base = {"title": "Flute Intro", "teacher": "Mia", "room": "Room C",
            "instrument": "flute", "date": "2026-12-21", "start_hour": 12,
            "capacity": 5, "price": 30}
    for bad in ({"title": ""}, {"teacher": " "}, {"room": ""},
                {"instrument": "banjo"}, {"level": "expert"},
                {"date": "21/12/2026"}, {"start_hour": 7},
                {"start_hour": 20, "duration_hours": 2},
                {"capacity": 0}, {"capacity": True}, {"price": 0}):
        assert client.post("/lessons", json={**base, **bad}).status_code == 400, bad
    assert client.get("/lessons/99").status_code == 404


def test_teacher_clash_409(client):
    r = client.post("/lessons", json={"title": "Violin Intro",
                    "teacher": "sara", "room": "Room C", "instrument": "violin",
                    "date": "2026-12-20", "start_hour": 11, "capacity": 5,
                    "price": 45})
    assert r.status_code == 409
    ok = {"title": "Violin Intro", "teacher": "Sara", "room": "Room C",
          "instrument": "violin", "date": "2026-12-20", "start_hour": 12,
          "capacity": 5, "price": 45}
    assert client.post("/lessons", json=ok).status_code == 201


def test_room_clash_409(client):
    r = client.post("/lessons", json={"title": "Drums Intro",
                    "teacher": "Leo", "room": "room a", "instrument": "drums",
                    "date": "2026-12-20", "start_hour": 11, "capacity": 4,
                    "price": 38})
    assert r.status_code == 409
    ok = {"title": "Drums Intro", "teacher": "Leo", "room": "Room A",
          "instrument": "drums", "date": "2026-12-21", "start_hour": 11,
          "capacity": 4, "price": 38}
    assert client.post("/lessons", json=ok).status_code == 201


def test_list_lessons_filter(client):
    titles = [l["title"] for l in
              client.get("/lessons?instrument=guitar").get_json()["lessons"]]
    assert titles == ["Guitar Basics"]
    assert len(client.get("/lessons?date=2026-12-20").get_json()["lessons"]) == 2
    assert len(client.get("/lessons?teacher=SARA").get_json()["lessons"]) == 1


def test_enrolment_total(client):
    e = enrol(client).get_json()
    assert e["total"] == 40.0 and e["status"] == "confirmed"
    assert e["brings_instrument"] is False


def test_enrolment_validation(client):
    assert enrol(client, student="").status_code == 400
    assert enrol(client, lesson_id="1").status_code == 400
    assert enrol(client, lesson_id=99).status_code == 404
    assert enrol(client, age=3).status_code == 400
    assert enrol(client, age="21").status_code == 400
    assert enrol(client, brings_instrument="yes").status_code == 400


def test_lesson_full_409(client):
    for i in range(6):
        assert enrol(client, student=f"Student{i}").status_code == 201
    assert enrol(client, student="Late").status_code == 409
    assert client.get("/lessons/1").get_json()["places_left"] == 0


def test_duplicate_enrolment_409(client):
    enrol(client)
    assert enrol(client, student="usman").status_code == 409
    assert enrol(client, lesson_id=2).status_code == 201


def test_cancel_frees_place(client):
    for i in range(6):
        enrol(client, student=f"Student{i}")
    assert client.post("/enrolments/1/cancel").get_json()["status"] == "cancelled"
    assert enrol(client, student="Late").status_code == 201


def test_cancel_errors(client):
    enrol(client)
    client.post("/enrolments/1/cancel")
    assert client.post("/enrolments/1/cancel").status_code == 409
    assert client.post("/enrolments/99/cancel").status_code == 404
    assert client.get("/enrolments/99").status_code == 404


def test_lesson_view_counts(client):
    enrol(client)
    enrol(client, student="Ali")
    lesson = client.get("/lessons/1").get_json()
    assert lesson["enrolled"] == 2 and lesson["places_left"] == 4


def test_revenue(client):
    enrol(client)
    enrol(client, student="Ali")
    enrol(client, lesson_id=2, brings_instrument=True)
    rev = client.get("/revenue").get_json()
    assert rev["total_revenue"] == 115.0 and rev["enrolments"] == 3
    assert rev["students"] == 2
    assert rev["by_lesson"] == {"1": 80.0, "2": 35.0}
    assert rev["by_instrument"] == {"piano": 80.0, "guitar": 35.0}
    assert rev["by_teacher"] == {"Sara": 80.0, "Omar": 35.0}


def test_revenue_excludes_cancelled_and_list_filter(client):
    enrol(client)
    enrol(client, lesson_id=2, student="Ali")
    client.post("/enrolments/1/cancel")
    rev = client.get("/revenue").get_json()
    assert rev["total_revenue"] == 35.0 and rev["enrolments"] == 1
    items = client.get("/enrolments?lesson_id=2").get_json()["enrolments"]
    assert len(items) == 1 and items[0]["student"] == "Ali"
