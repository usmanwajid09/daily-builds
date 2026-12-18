import os,sys; sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
import pytest
from golf_course_api.golf_course_api import create_app


@pytest.fixture()
def client():
    c = create_app().test_client()
    c.post("/tee-times", json={"date": "2026-12-26", "start_time": "08:00", "holes": 18, "green_fee": 45})
    c.post("/tee-times", json={"date": "2026-12-26", "start_time": "08:10", "holes": 18, "green_fee": 45})
    c.post("/tee-times", json={"date": "2026-12-27", "start_time": "09:00", "holes": 9, "green_fee": 25})
    return c


def book(client, **kw):
    payload = {"tee_time_id": 1, "player": "Usman", "party_size": 4}
    payload.update(kw)
    return client.post("/bookings", json=payload)


def test_create_and_get_tee_time(client):
    t = client.get("/tee-times/1").get_json()
    assert t["start_time"] == "08:00" and t["holes"] == 18 and t["booked"] is False


def test_tee_time_validation(client):
    base = {"date": "2026-12-28", "start_time": "10:00", "holes": 18, "green_fee": 40}
    assert client.post("/tee-times", json={**base, "date": "28-12-2026"}).status_code == 400
    assert client.post("/tee-times", json={**base, "start_time": "8am"}).status_code == 400
    assert client.post("/tee-times", json={**base, "start_time": "25:00"}).status_code == 400
    assert client.post("/tee-times", json={**base, "holes": 12}).status_code == 400
    assert client.post("/tee-times", json={**base, "holes": True}).status_code == 400
    assert client.post("/tee-times", json={**base, "green_fee": 0}).status_code == 400
    assert client.get("/tee-times/99").status_code == 404


def test_tee_time_clash_409(client):
    r = client.post("/tee-times", json={"date": "2026-12-26", "start_time": "08:00", "green_fee": 50})
    assert r.status_code == 409
    r = client.post("/tee-times", json={"date": "2026-12-27", "start_time": "08:00", "green_fee": 50})
    assert r.status_code == 201


def test_booking_green_fees(client):
    b = book(client).get_json()
    assert b["total"] == 180.0 and b["green_fee_each"] == 45.0 and b["date"] == "2026-12-26"
    assert client.get("/tee-times/1").get_json()["booked"] is True


def test_party_size_limits(client):
    assert book(client, party_size=0).status_code == 400
    assert book(client, party_size=5).status_code == 400
    assert book(client, party_size=True).status_code == 400
    assert book(client, party_size=1).status_code == 201


def test_booking_clash_409(client):
    book(client)
    assert book(client, player="Sara", party_size=2).status_code == 409


def test_booking_validation(client):
    assert book(client, tee_time_id="1").status_code == 400
    assert book(client, tee_time_id=99).status_code == 404
    assert book(client, player="").status_code == 400
    assert client.get("/bookings/99").status_code == 404


def test_cancel_booking_frees_tee_time(client):
    book(client)
    assert client.post("/bookings/1/cancel").get_json()["status"] == "cancelled"
    assert book(client, player="Sara", party_size=2).status_code == 201
    assert client.post("/bookings/1/cancel").status_code == 409
    assert client.post("/bookings/99/cancel").status_code == 404


def test_cancel_tee_time_cancels_booking(client):
    book(client)
    assert client.post("/tee-times/1/cancel").get_json()["status"] == "cancelled"
    assert client.get("/bookings/1").get_json()["status"] == "cancelled"
    assert book(client, player="Sara").status_code == 409
    assert client.post("/tee-times/1/cancel").status_code == 409
    assert client.post("/tee-times/99/cancel").status_code == 404


def test_list_available(client):
    book(client)
    slots = client.get("/tee-times?date=2026-12-26&available=true").get_json()["tee_times"]
    assert [s["start_time"] for s in slots] == ["08:10"]


def test_daily_revenue(client):
    book(client)
    book(client, tee_time_id=2, player="Ali", party_size=2)
    rev = client.get("/revenue?date=2026-12-26").get_json()
    assert rev["total_revenue"] == 270.0 and rev["bookings"] == 2 and rev["players"] == 6
    assert client.get("/revenue?date=2026-12-27").get_json()["total_revenue"] == 0


def test_total_revenue_by_date(client):
    book(client)
    book(client, tee_time_id=3, player="Ali", party_size=2)
    rev = client.get("/revenue").get_json()
    assert rev["total_revenue"] == 230.0 and rev["players"] == 6
    assert rev["by_date"] == {"2026-12-26": 180.0, "2026-12-27": 50.0}


def test_revenue_excludes_cancelled(client):
    book(client)
    client.post("/bookings/1/cancel")
    assert client.get("/revenue").get_json()["total_revenue"] == 0
