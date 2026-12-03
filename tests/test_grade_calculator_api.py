"""Tests for the grade_calculator_api Flask app, using Flask's test client."""
import os
import sys

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))

import pytest

from grade_calculator_api.app import create_app


@pytest.fixture
def client():
    app = create_app()
    app.config["TESTING"] = True
    return app.test_client()


def _add(client, name="Data Structures", credits=3, grade="A"):
    return client.post("/courses", json={"name": name, "credits": credits, "grade": grade})


def test_gpa_starts_empty(client):
    summary = client.get("/gpa").get_json()
    assert summary["gpa"] == 0.0
    assert summary["total_credits"] == 0
    assert summary["courses"] == []


def test_add_letter_grade_course(client):
    resp = _add(client)
    assert resp.status_code == 201
    assert resp.get_json() == {
        "name": "Data Structures", "credits": 3, "grade": "A", "points": 4.0}


def test_add_percentage_course(client):
    resp = _add(client, name="OS", credits=4, grade=85)
    assert resp.status_code == 201
    assert resp.get_json()["grade"] == "B"
    assert resp.get_json()["points"] == 3.0


def test_percentage_boundaries(client):
    assert _add(client, name="C1", grade=90).get_json()["grade"] == "A"
    assert _add(client, name="C2", grade=89).get_json()["grade"] == "B"
    assert _add(client, name="C3", grade=70).get_json()["grade"] == "C"
    assert _add(client, name="C4", grade=60).get_json()["grade"] == "D"
    assert _add(client, name="C5", grade=59).get_json()["grade"] == "F"


def test_lowercase_letter_accepted(client):
    assert _add(client, grade="b").get_json()["grade"] == "B"


def test_weighted_gpa(client):
    _add(client, "A-course", 3, "A")
    _add(client, "B-course", 3, "B")
    _add(client, "C-course", 4, "C")
    summary = client.get("/gpa").get_json()
    # (4*3 + 3*3 + 2*4) / 10 = 29/10
    assert summary["gpa"] == 2.9
    assert summary["total_credits"] == 10
    assert len(summary["courses"]) == 3


def test_gpa_includes_per_course_points(client):
    _add(client, "A-course", 2, "A")
    course = client.get("/gpa").get_json()["courses"][0]
    assert course["points"] == 4.0


def test_bad_letter_rejected(client):
    resp = _add(client, grade="Z")
    assert resp.status_code == 400
    assert "grade" in resp.get_json()["error"]


def test_percentage_out_of_range_rejected(client):
    assert _add(client, grade=150).status_code == 400
    assert _add(client, grade=-1).status_code == 400


def test_bad_credits_rejected(client):
    assert _add(client, credits=0).status_code == 400
    assert _add(client, credits=-3).status_code == 400
    assert _add(client, credits="three").status_code == 400


def test_missing_name_rejected(client):
    assert client.post("/courses", json={"credits": 3, "grade": "A"}).status_code == 400
