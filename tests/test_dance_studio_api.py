import os,sys; sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
import pytest
from dance_studio_api.dance_studio_api import create_app


@pytest.fixture()
def client():
    c = create_app().test_client()
    c.post("/classes", json={"title": "Salsa Social", "instructor": "Lena",
           "studio": "Room A", "date": "2026-12-20", "start_hour": 18,
           "duration_hours": 2, "capacity": 20, "price": 15, "style": "salsa"})
    c.post("/classes", json={"title": "Ballet Barre", "instructor": "Noor",
           "studio": "Room B", "date": "2026-12-20", "start_hour": 18,
           "duration_hours": 1, "capacity": 12, "price": 12, "style": "ballet"})
    return c


def book(client, **kw):
    payload = {"class_id": 1, "customer": "Usman", "seats": 2}
    payload.update(kw)
    return client.post("/bookings", json=payload)


def test_create_and_get_class(client):
    c = client.get("/classes/1").get_json()
    assert c["capacity"] == 20 and c["seats_left"] == 20
    assert c["partner_required"] is True
    assert client.get("/classes/2").get_json()["partner_required"] is False


def test_class_validation(client):
    base = {"title": "X", "instructor": "Jo", "studio": "Room C",
            "date": "2026-12-21", "start_hour": 10, "duration_hours": 1,
            "capacity": 10, "price": 10, "style": "hiphop"}
    for bad in ({"title": ""}, {"studio": ""}, {"date": "20/12/2026"},
                {"capacity": 1}, {"capacity": True}, {"price": -5},
                {"style": "breakdance"}, {"level": "expert"},
                {"start_hour": 22, "duration_hours": 2}):
        assert client.post("/classes", json={**base, **bad}).status_code == 400, bad
    assert client.get("/classes/99").status_code == 404


def test_studio_clash_409(client):
    r = client.post("/classes", json={"title": "Clash", "instructor": "Jo",
                    "studio": "room a", "date": "2026-12-20", "start_hour": 19,
                    "duration_hours": 1, "capacity": 10, "price": 10,
                    "style": "hiphop"})
    assert r.status_code == 409


def test_instructor_clash_409(client):
    r = client.post("/classes", json={"title": "Clash", "instructor": "Lena",
                    "studio": "Room C", "date": "2026-12-20", "start_hour": 19,
                    "duration_hours": 1, "capacity": 10, "price": 10,
                    "style": "tango"})
    assert r.status_code == 409
    ok = {"title": "Late", "instructor": "Lena", "studio": "Room A",
          "date": "2026-12-20", "start_hour": 20, "duration_hours": 1,
          "capacity": 10, "price": 10, "style": "tango"}
    assert client.post("/classes", json=ok).status_code == 201


def test_list_classes_filter(client):
    titles = [c["title"] for c in
              client.get("/classes?style=ballet").get_json()["classes"]]
    assert titles == ["Ballet Barre"]
    assert len(client.get("/classes?date=2026-12-20").get_json()["classes"]) == 2


def test_booking_total(client):
    b = book(client).get_json()
    assert b["total"] == 30.0 and b["status"] == "confirmed"


def test_partner_style_even_seats(client):
    assert book(client, seats=3).status_code == 400
    assert book(client, seats=1).status_code == 400
    assert book(client, class_id=2, seats=3).status_code == 201


def test_booking_validation(client):
    assert book(client, customer="").status_code == 400
    assert book(client, seats=0).status_code == 400
    assert book(client, class_id="1").status_code == 400
    assert book(client, class_id=99).status_code == 404


def test_booking_over_capacity_409(client):
    assert book(client, class_id=2, seats=13).status_code == 409
    book(client, class_id=2, seats=12)
    assert book(client, class_id=2, customer="Ali", seats=1).status_code == 409


def test_duplicate_booking_409(client):
    book(client)
    assert book(client, customer="usman").status_code == 409
    assert book(client, class_id=2, seats=1).status_code == 201


def test_cancel_frees_seats(client):
    book(client, class_id=2, seats=12)
    assert client.post("/bookings/1/cancel").get_json()["status"] == "cancelled"
    assert book(client, class_id=2, customer="Ali", seats=12).status_code == 201


def test_cancel_errors(client):
    book(client)
    client.post("/bookings/1/cancel")
    assert client.post("/bookings/1/cancel").status_code == 409
    assert client.post("/bookings/99/cancel").status_code == 404
    assert client.get("/bookings/99").status_code == 404


def test_revenue(client):
    book(client)
    book(client, class_id=2, customer="Ali", seats=3)
    rev = client.get("/revenue").get_json()
    assert rev["total_revenue"] == 66.0 and rev["dancers"] == 5
    assert rev["by_class"] == {"1": 30.0, "2": 36.0}
    assert rev["by_style"] == {"salsa": 30.0, "ballet": 36.0}


def test_revenue_excludes_cancelled(client):
    book(client)
    client.post("/bookings/1/cancel")
    rev = client.get("/revenue").get_json()
    assert rev["total_revenue"] == 0 and rev["by_style"] == {}
