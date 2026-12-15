import os,sys; sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
import pytest
from trampoline_park_api.trampoline_park_api import create_app


@pytest.fixture()
def client():
    c = create_app().test_client()
    c.post("/slots", json={"date": "2026-12-20", "start_hour": 14, "capacity": 30})
    return c


def book(client, **kw):
    payload = {"slot_id": 1, "customer": "Usman", "jumpers": 4, "grip_socks": 2}
    payload.update(kw)
    return client.post("/bookings", json=payload)


def test_create_slot(client):
    slot = client.get("/slots/1").get_json()
    assert slot["capacity"] == 30 and slot["booked"] == 0 and slot["remaining"] == 30


def test_duplicate_slot_409(client):
    r = client.post("/slots", json={"date": "2026-12-20", "start_hour": 14, "capacity": 10})
    assert r.status_code == 409


def test_slot_validation(client):
    assert client.post("/slots", json={"date": "20-12-2026", "start_hour": 14, "capacity": 10}).status_code == 400
    assert client.post("/slots", json={"date": "2026-12-20", "start_hour": 24, "capacity": 10}).status_code == 400
    assert client.post("/slots", json={"date": "2026-12-20", "start_hour": 15, "capacity": 0}).status_code == 400
    assert client.get("/slots/99").status_code == 404


def test_booking_pricing_with_socks(client):
    r = book(client)
    assert r.status_code == 201
    b = r.get_json()
    assert b["ticket_cost"] == 48.0 and b["sock_cost"] == 5.0 and b["total"] == 53.0
    assert b["is_party"] is False and b["discount"] == 0.0


def test_socks_default_to_jumpers(client):
    r = client.post("/bookings", json={"slot_id": 1, "customer": "A", "jumpers": 3})
    assert r.get_json()["grip_socks"] == 3


def test_capacity_409_when_full(client):
    book(client, jumpers=28, grip_socks=0)
    assert book(client, customer="Ali", jumpers=3, grip_socks=0).status_code == 409
    assert book(client, customer="Ali", jumpers=2, grip_socks=0).status_code == 201
    assert client.get("/slots/1").get_json()["remaining"] == 0


def test_booking_validation(client):
    assert book(client, jumpers=0).status_code == 400
    assert book(client, customer="").status_code == 400
    assert book(client, grip_socks=9).status_code == 400
    assert book(client, slot_id=99).status_code == 404


def test_party_booking_discount(client):
    r = client.post("/party-bookings", json={"slot_id": 1, "customer": "Sara", "jumpers": 12})
    assert r.status_code == 201
    b = r.get_json()
    assert b["ticket_cost"] == 144.0 and b["discount"] == 21.6
    assert b["sock_cost"] == 30.0 and b["total"] == 152.4 and b["is_party"] is True


def test_party_minimum_jumpers(client):
    r = client.post("/party-bookings", json={"slot_id": 1, "customer": "Sara", "jumpers": 9})
    assert r.status_code == 400


def test_party_respects_capacity(client):
    book(client, jumpers=25, grip_socks=0)
    r = client.post("/party-bookings", json={"slot_id": 1, "customer": "Sara", "jumpers": 10})
    assert r.status_code == 409


def test_cancel_frees_capacity(client):
    bid = book(client, jumpers=30, grip_socks=0).get_json()["id"]
    assert book(client, customer="Ali", jumpers=1, grip_socks=0).status_code == 409
    assert client.post(f"/bookings/{bid}/cancel").status_code == 200
    assert book(client, customer="Ali", jumpers=1, grip_socks=0).status_code == 201


def test_double_cancel_409_and_404s(client):
    bid = book(client).get_json()["id"]
    client.post(f"/bookings/{bid}/cancel")
    assert client.post(f"/bookings/{bid}/cancel").status_code == 409
    assert client.post("/bookings/99/cancel").status_code == 404
    assert client.get("/bookings/99").status_code == 404


def test_revenue_summary(client):
    book(client)  # 53.0
    client.post("/party-bookings", json={"slot_id": 1, "customer": "Sara", "jumpers": 10, "grip_socks": 0})
    rev = client.get("/revenue").get_json()
    assert rev["bookings"] == 2 and rev["party_bookings"] == 1 and rev["jumpers"] == 14
    assert rev["sock_revenue"] == 5.0 and rev["discounts_given"] == 18.0
    assert rev["total_revenue"] == 53.0 + 102.0


def test_list_slots_filter_by_date(client):
    client.post("/slots", json={"date": "2026-12-21", "start_hour": 14, "capacity": 20})
    assert len(client.get("/slots?date=2026-12-20").get_json()["slots"]) == 1
    assert len(client.get("/slots").get_json()["slots"]) == 2
