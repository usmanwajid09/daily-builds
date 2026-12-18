import os,sys; sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
import pytest
from campsite_api.campsite_api import create_app


@pytest.fixture()
def client():
    c = create_app().test_client()
    c.post("/pitches", json={"name": "Lakeside 1", "capacity": 6, "price_per_night": 35})
    c.post("/pitches", json={"name": "Woodland 2", "capacity": 4, "price_per_night": 25})
    return c


def book(client, **kw):
    payload = {"pitch_id": 1, "guest": "Usman", "check_in": "2026-12-24",
               "check_out": "2026-12-27", "guests": 4}
    payload.update(kw)
    return client.post("/bookings", json=payload)


def test_create_and_get_pitch(client):
    p = client.get("/pitches/1").get_json()
    assert p["capacity"] == 6 and p["price_per_night"] == 35.0 and p["active_bookings"] == 0


def test_pitch_validation(client):
    assert client.post("/pitches", json={"name": "", "capacity": 4, "price_per_night": 20}).status_code == 400
    assert client.post("/pitches", json={"name": "X", "capacity": 0, "price_per_night": 20}).status_code == 400
    assert client.post("/pitches", json={"name": "X", "capacity": True, "price_per_night": 20}).status_code == 400
    assert client.post("/pitches", json={"name": "X", "capacity": 4, "price_per_night": -5}).status_code == 400
    assert client.get("/pitches/99").status_code == 404


def test_pitch_duplicate_name_409(client):
    r = client.post("/pitches", json={"name": "lakeside 1", "capacity": 2, "price_per_night": 10})
    assert r.status_code == 409


def test_list_pitches_filter(client):
    names = [p["name"] for p in client.get("/pitches?min_capacity=5").get_json()["pitches"]]
    assert names == ["Lakeside 1"]


def test_booking_total_and_nights(client):
    b = book(client).get_json()
    assert b["nights"] == 3 and b["total"] == 105.0 and b["status"] == "confirmed"


def test_booking_validation(client):
    assert book(client, guest="").status_code == 400
    assert book(client, check_in="24-12-2026").status_code == 400
    assert book(client, check_out="2026-12-24").status_code == 400
    assert book(client, guests=0).status_code == 400
    assert book(client, pitch_id="1").status_code == 400
    assert book(client, pitch_id=99).status_code == 404


def test_booking_over_capacity_409(client):
    assert book(client, guests=7).status_code == 409


def test_booking_overlap_409(client):
    book(client)
    assert book(client, guest="Sara", check_in="2026-12-26", check_out="2026-12-28").status_code == 409
    assert book(client, guest="Sara", check_in="2026-12-23", check_out="2026-12-25").status_code == 409


def test_back_to_back_and_other_pitch_ok(client):
    book(client)
    assert book(client, guest="Sara", check_in="2026-12-27", check_out="2026-12-29").status_code == 201
    assert book(client, pitch_id=2, guests=2).status_code == 201


def test_cancel_frees_pitch(client):
    book(client)
    assert client.post("/bookings/1/cancel").get_json()["status"] == "cancelled"
    assert book(client, guest="Sara").status_code == 201


def test_cancel_errors(client):
    book(client)
    client.post("/bookings/1/cancel")
    assert client.post("/bookings/1/cancel").status_code == 409
    assert client.post("/bookings/99/cancel").status_code == 404
    assert client.get("/bookings/99").status_code == 404


def test_pitch_view_counts(client):
    book(client)
    p = client.get("/pitches/1").get_json()
    assert p["active_bookings"] == 1 and p["nights_booked"] == 3


def test_revenue(client):
    book(client)
    book(client, pitch_id=2, guest="Ali", check_out="2026-12-26", guests=2)
    rev = client.get("/revenue").get_json()
    assert rev["total_revenue"] == 155.0 and rev["nights_sold"] == 5 and rev["bookings"] == 2
    assert rev["by_pitch"] == {"1": 105.0, "2": 50.0}


def test_revenue_excludes_cancelled(client):
    book(client)
    client.post("/bookings/1/cancel")
    assert client.get("/revenue").get_json()["total_revenue"] == 0
