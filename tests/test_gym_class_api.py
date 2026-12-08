"""Tests for gym_class_api, using Flask's test client."""
import pytest

from gym_class_api.app import create_app


@pytest.fixture
def client():
    app = create_app()
    app.config["TESTING"] = True
    return app.test_client()


def _class(client, **over):
    payload = {"name": "Spin", "instructor": "Ali", "day": "monday", "time": "07:00", "capacity": 2}
    payload.update(over)
    resp = client.post("/classes", json=payload)
    assert resp.status_code == 201, resp.get_json()
    return resp.get_json()


def _book(client, class_id, name):
    return client.post(f"/classes/{class_id}/book", json={"member_name": name})


def test_create_and_fetch(client):
    cls = _class(client)
    assert cls["spots_left"] == 2 and cls["booked"] == [] and cls["waitlist"] == []
    assert client.get(f"/classes/{cls['id']}").get_json() == cls


def test_create_validation(client):
    for payload in ({"instructor": "A", "day": "monday", "time": "7", "capacity": 1},
                    {"name": "X", "instructor": "A", "day": "funday", "time": "7", "capacity": 1},
                    {"name": "X", "instructor": "A", "day": "monday", "time": "7", "capacity": 0},
                    {"name": "X", "instructor": "A", "day": "monday", "time": "7", "capacity": 1.5},
                    {"name": "X", "instructor": " ", "day": "monday", "time": "7", "capacity": 1}):
        assert client.post("/classes", json=payload).status_code == 400, payload
    assert client.post("/classes", json="nope").status_code == 400


def test_missing_class_404(client):
    assert client.get("/classes/99").status_code == 404
    assert _book(client, 99, "Usman").status_code == 404
    assert client.get("/classes/99/roster").status_code == 404


def test_book_spot(client):
    cls = _class(client)
    resp = _book(client, cls["id"], "Usman")
    assert resp.status_code == 201
    assert resp.get_json() == {"member_name": "Usman", "status": "booked", "spots_left": 1}


def test_full_class_waitlists(client):
    cls = _class(client, capacity=1)
    _book(client, cls["id"], "Usman")
    resp = _book(client, cls["id"], "Hamza")
    assert resp.get_json()["status"] == "waitlisted"
    assert resp.get_json()["waitlist_position"] == 1
    assert _book(client, cls["id"], "Sara").get_json()["waitlist_position"] == 2


def test_duplicate_booking_conflict(client):
    cls = _class(client, capacity=1)
    _book(client, cls["id"], "Usman")
    assert _book(client, cls["id"], "usman").status_code == 409
    _book(client, cls["id"], "Hamza")
    assert _book(client, cls["id"], "Hamza").status_code == 409


def test_book_validation(client):
    cls = _class(client)
    assert client.post(f"/classes/{cls['id']}/book", json={}).status_code == 400
    assert client.post(f"/classes/{cls['id']}/book", json={"member_name": " "}).status_code == 400


def test_cancel_promotes_waitlist(client):
    cls = _class(client, capacity=1)
    _book(client, cls["id"], "Usman")
    _book(client, cls["id"], "Hamza")
    resp = client.post(f"/classes/{cls['id']}/cancel", json={"member_name": "Usman"})
    assert resp.get_json()["promoted"] == "Hamza"
    roster = client.get(f"/classes/{cls['id']}/roster").get_json()
    assert roster["booked"] == ["Hamza"] and roster["waitlist"] == [] and roster["spots_left"] == 0


def test_cancel_waitlisted(client):
    cls = _class(client, capacity=1)
    _book(client, cls["id"], "Usman")
    _book(client, cls["id"], "Hamza")
    resp = client.post(f"/classes/{cls['id']}/cancel", json={"member_name": "hamza"})
    assert resp.get_json()["promoted"] is None
    assert client.get(f"/classes/{cls['id']}/roster").get_json()["booked"] == ["Usman"]


def test_cancel_unknown_member_404(client):
    cls = _class(client)
    assert client.post(f"/classes/{cls['id']}/cancel",
                       json={"member_name": "Ghost"}).status_code == 404


def test_cancel_frees_spot(client):
    cls = _class(client, capacity=1)
    _book(client, cls["id"], "Usman")
    client.post(f"/classes/{cls['id']}/cancel", json={"member_name": "Usman"})
    assert _book(client, cls["id"], "Sara").get_json()["status"] == "booked"


def test_list_filters(client):
    _class(client)
    _class(client, name="Yoga", instructor="Ayesha", day="tuesday")
    assert len(client.get("/classes").get_json()) == 2
    assert len(client.get("/classes?day=tuesday").get_json()) == 1
    assert len(client.get("/classes?instructor=ali").get_json()) == 1
    assert client.get("/classes?day=bogus").status_code == 400


def test_roster(client):
    cls = _class(client)
    _book(client, cls["id"], "Usman")
    roster = client.get(f"/classes/{cls['id']}/roster").get_json()
    assert roster == {"class_id": cls["id"], "name": "Spin", "booked": ["Usman"],
                      "waitlist": [], "spots_left": 1}
