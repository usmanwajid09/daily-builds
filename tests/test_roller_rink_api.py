import os,sys; sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
import pytest
from roller_rink_api.roller_rink_api import create_app


@pytest.fixture()
def client():
    c = create_app().test_client()
    c.post("/skates", json={"size": 42, "stock": 3})
    c.post("/skates", json={"size": 38, "stock": 5})
    c.post("/sessions", json={"date": "2026-12-20", "start_hour": 18,
                              "hours": 2, "capacity": 10})
    return c


def book(client, **kw):
    payload = {"session_id": 1, "customer": "Usman", "tickets": 4,
               "skate_rentals": 3, "skate_size": 42}
    payload.update(kw)
    return client.post("/bookings", json=payload)


def test_create_session_and_spots(client):
    s = client.get("/sessions/1").get_json()
    assert s["capacity"] == 10 and s["spots_left"] == 10 and s["end_hour"] == 20


def test_session_overlap_409(client):
    clash = client.post("/sessions", json={"date": "2026-12-20", "start_hour": 19,
                                           "capacity": 10})
    assert clash.status_code == 409
    ok = client.post("/sessions", json={"date": "2026-12-20", "start_hour": 20,
                                        "capacity": 10})
    assert ok.status_code == 201


def test_session_validation(client):
    assert client.post("/sessions", json={"date": "bad", "start_hour": 18,
                                          "capacity": 10}).status_code == 400
    assert client.post("/sessions", json={"date": "2026-12-21", "start_hour": 18,
                                          "capacity": 0}).status_code == 400
    assert client.post("/sessions", json={"date": "2026-12-21", "start_hour": 23,
                                          "hours": 2, "capacity": 10}).status_code == 400
    assert client.get("/sessions/99").status_code == 404


def test_skate_stock_adds_up(client):
    r = client.post("/skates", json={"size": 42, "stock": 2})
    assert r.get_json()["stock"] == 5
    sizes = {s["size"]: s["stock"] for s in client.get("/skates").get_json()["skates"]}
    assert sizes == {38: 5, 42: 5}


def test_skate_validation(client):
    assert client.post("/skates", json={"size": 10, "stock": 1}).status_code == 400
    assert client.post("/skates", json={"size": 42, "stock": 0}).status_code == 400


def test_booking_pricing(client):
    r = book(client)
    assert r.status_code == 201
    b = r.get_json()
    assert b["ticket_cost"] == 40.0 and b["rental_cost"] == 15.0
    assert b["total"] == 55.0
    assert client.get("/sessions/1").get_json()["spots_left"] == 6


def test_booking_without_rentals(client):
    r = book(client, tickets=2, skate_rentals=0, skate_size=None)
    assert r.status_code == 201 and r.get_json()["total"] == 20.0
    assert r.get_json()["skate_size"] is None


def test_skate_stock_per_session_409(client):
    book(client)  # rents all 3 pairs of size 42
    out = book(client, customer="Ali", tickets=2, skate_rentals=1)
    assert out.status_code == 409
    # another size still available
    assert book(client, customer="Ali", tickets=2, skate_rentals=2,
                skate_size=38).status_code == 201


def test_unknown_skate_size_404(client):
    assert book(client, skate_size=45).status_code == 404
    assert book(client, skate_size=None).status_code == 400


def test_session_capacity_409(client):
    assert book(client, tickets=11, skate_rentals=0, skate_size=None).status_code == 409
    book(client, tickets=8, skate_rentals=0, skate_size=None)
    assert book(client, tickets=3, skate_rentals=0,
                skate_size=None).status_code == 409
    assert book(client, tickets=2, skate_rentals=0,
                skate_size=None).status_code == 201


def test_booking_validation(client):
    assert book(client, session_id=99).status_code == 404
    assert book(client, customer=" ").status_code == 400
    assert book(client, tickets=0).status_code == 400
    assert book(client, skate_rentals=5).status_code == 400  # more than tickets


def test_cancel_booking_frees_spots_and_skates(client):
    book(client)
    assert client.post("/bookings/1/cancel").status_code == 200
    assert client.post("/bookings/1/cancel").status_code == 409
    assert client.get("/sessions/1").get_json()["spots_left"] == 10
    assert book(client, customer="Ali").status_code == 201  # size 42 free again


def test_cancel_session_blocks_bookings_and_revenue(client):
    book(client)
    assert client.post("/sessions/1/cancel").status_code == 200
    assert book(client, customer="Ali", skate_rentals=0,
                skate_size=None).status_code == 409
    assert client.get("/revenue").get_json()["total_revenue"] == 0


def test_revenue_breakdown(client):
    book(client)
    book(client, customer="Sara", tickets=2, skate_rentals=2, skate_size=38)
    data = client.get("/revenue").get_json()
    assert data["tickets_sold"] == 6 and data["skates_rented"] == 5
    assert data["ticket_revenue"] == 60.0 and data["rental_revenue"] == 25.0
    assert data["total_revenue"] == 85.0
    assert len(client.get("/bookings?session_id=1").get_json()["bookings"]) == 2
    assert client.get("/bookings/99").status_code == 404
