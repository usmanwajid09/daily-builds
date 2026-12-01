"""Tests for the course enrollment API."""
import pytest

from course_enrollment_api.app import create_app


@pytest.fixture()
def client():
    return create_app().test_client()


def _course(client, code="CS4031", title="Compiler Construction", capacity=2):
    resp = client.post("/courses", json={
        "code": code, "title": title, "capacity": capacity})
    assert resp.status_code == 201
    return resp.get_json()


def _student(client, name="Usman Wajid", email="l236038@lhr.nu.edu.pk"):
    resp = client.post("/students", json={"name": name, "email": email})
    assert resp.status_code == 201
    return resp.get_json()


def _enroll(client, course_id, student_id, expected=201):
    resp = client.post(f"/courses/{course_id}/enroll",
                       json={"student_id": student_id})
    assert resp.status_code == expected
    return resp.get_json()


def test_create_course_and_student(client):
    course = _course(client)
    assert course["code"] == "CS4031" and course["seats_left"] == 2
    student = _student(client)
    assert student["email"] == "l236038@lhr.nu.edu.pk"


def test_create_validation(client):
    resp = client.post("/courses", json={
        "code": "CS1", "title": "X", "capacity": 0})
    assert resp.status_code == 400
    resp = client.post("/courses", json={
        "code": "CS1", "title": "X", "capacity": "two"})
    assert resp.status_code == 400
    _course(client, code="CS4031")
    resp = client.post("/courses", json={
        "code": "cs4031", "title": "Again", "capacity": 5})
    assert resp.status_code == 409  # code is case-insensitive unique
    resp = client.post("/students", json={"name": "X", "email": "no-at-sign"})
    assert resp.status_code == 400
    _student(client)
    resp = client.post("/students", json={
        "name": "Y", "email": "L236038@LHR.NU.EDU.PK"})
    assert resp.status_code == 409  # email is case-insensitive unique


def test_enroll_until_full_then_waitlist(client):
    course = _course(client, capacity=2)
    s1 = _student(client)
    s2 = _student(client, "Ayesha", "ayesha@example.com")
    s3 = _student(client, "Bilal", "bilal@example.com")
    assert _enroll(client, course["id"], s1["id"])["status"] == "enrolled"
    assert _enroll(client, course["id"], s2["id"])["status"] == "enrolled"
    result = _enroll(client, course["id"], s3["id"])
    assert result["status"] == "waitlisted" and result["position"] == 1
    fetched = client.get(f"/courses/{course['id']}").get_json()
    assert fetched["enrolled_count"] == 2 and fetched["waitlist_count"] == 1
    assert fetched["seats_left"] == 0


def test_duplicate_enroll_409(client):
    course = _course(client)
    student = _student(client)
    _enroll(client, course["id"], student["id"])
    resp = client.post(f"/courses/{course['id']}/enroll",
                       json={"student_id": student["id"]})
    assert resp.status_code == 409
    assert client.post("/courses/99/enroll",
                       json={"student_id": student["id"]}).status_code == 404
    assert client.post(f"/courses/{course['id']}/enroll",
                       json={"student_id": 99}).status_code == 404


def test_drop_promotes_waitlist(client):
    course = _course(client, capacity=2)
    s1 = _student(client)
    s2 = _student(client, "Ayesha", "ayesha@example.com")
    s3 = _student(client, "Bilal", "bilal@example.com")
    _enroll(client, course["id"], s1["id"])
    _enroll(client, course["id"], s2["id"])
    _enroll(client, course["id"], s3["id"])
    dropped = client.post(f"/courses/{course['id']}/drop",
                          json={"student_id": s1["id"]}).get_json()
    assert dropped["promoted_student_id"] == s3["id"]
    fetched = client.get(f"/courses/{course['id']}").get_json()
    assert fetched["enrolled_count"] == 2 and fetched["waitlist_count"] == 0
    assert [s["id"] for s in fetched["enrolled"]] == [s2["id"], s3["id"]]


def test_drop_waitlisted_student(client):
    course = _course(client, capacity=1)
    s1 = _student(client)
    s2 = _student(client, "Ayesha", "ayesha@example.com")
    _enroll(client, course["id"], s1["id"])
    _enroll(client, course["id"], s2["id"])
    dropped = client.post(f"/courses/{course['id']}/drop",
                          json={"student_id": s2["id"]}).get_json()
    assert dropped["promoted_student_id"] is None
    fetched = client.get(f"/courses/{course['id']}").get_json()
    assert fetched["waitlist_count"] == 0 and fetched["enrolled_count"] == 1


def test_drop_not_enrolled_404(client):
    course = _course(client)
    student = _student(client)
    resp = client.post(f"/courses/{course['id']}/drop",
                       json={"student_id": student["id"]})
    assert resp.status_code == 404


def test_student_schedule(client):
    course = _course(client, capacity=1)
    other = _course(client, code="CS3002", title="InfoSec", capacity=5)
    s1 = _student(client)
    s2 = _student(client, "Ayesha", "ayesha@example.com")
    _enroll(client, course["id"], s1["id"])
    _enroll(client, course["id"], s2["id"])  # waitlisted
    _enroll(client, other["id"], s2["id"])
    schedule = client.get(f"/students/{s2['id']}/schedule").get_json()
    assert schedule["enrolled_count"] == 1
    assert schedule["waitlisted_count"] == 1
    assert schedule["enrolled"][0]["code"] == "CS3002"
    assert schedule["waitlisted"][0]["code"] == "CS4031"
    assert schedule["waitlisted"][0]["waitlist_position"] == 1
    assert client.get("/students/99/schedule").status_code == 404


def test_delete_course(client):
    course = _course(client)
    assert client.delete(f"/courses/{course['id']}").status_code == 200
    assert client.get(f"/courses/{course['id']}").status_code == 404
    assert client.delete("/courses/99").status_code == 404
