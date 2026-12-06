"""Tests for the bus_booking_api Flask app, using Flask's test client."""
import pytest

from bus_booking_api.app import create_app


@pytest.fixture
def client():
    app = create_app()
    app.config["TESTING"] = True
    return app.test_client()


ROUTE = {
    "name": "Daewoo Express",
    "origin": "Lahore",
    "destination": "Islamabad",
    "date": "2026-12-20",
    "departure_time": "08:00",
    "fare_per_seat": 1800,
    "total_seats": 4,
}


def _make_route(client, **overrides):
    payload = {**ROUTE, **overrides}
    resp = client.post("/routes", json=payload)
    assert resp.status_code == 201
    return resp.get_json()


def _book(client, route_id, name="Usman Wajid", seat=1):
    return client.post(
        "/bookings",
        json={"route_id": route_id, "passenger_name": name, "seat_number": seat},
    )


def test_create_route_returns_201_with_id(client):
    resp = client.post("/routes", json=ROUTE)
    assert resp.status_code == 201
    assert resp.get_json() == {"id": 1, **ROUTE}


def test_create_route_rejects_missing_fields(client):
    for field in ("name", "origin", "destination", "date", "departure_time",
                  "fare_per_seat", "total_seats"):
        payload = {k: v for k, v in ROUTE.items() if k != field}
        resp = client.post("/routes", json=payload)
        assert resp.status_code == 400, field
        assert "error" in resp.get_json()


def test_create_route_rejects_bad_date_and_time(client):
    resp = client.post("/routes", json={**ROUTE, "date": "20/12/2026"})
    assert resp.status_code == 400
    assert "date" in resp.get_json()["error"]
    resp = client.post("/routes", json={**ROUTE, "date": "2026-02-30"})
    assert resp.status_code == 400
    resp = client.post("/routes", json={**ROUTE, "departure_time": "8am"})
    assert resp.status_code == 400
    assert "departure_time" in resp.get_json()["error"]
    resp = client.post("/routes", json={**ROUTE, "departure_time": "25:00"})
    assert resp.status_code == 400


def test_create_route_rejects_non_positive_fare_and_seats(client):
    assert client.post("/routes", json={**ROUTE, "fare_per_seat": 0}).status_code == 400
    assert client.post("/routes", json={**ROUTE, "fare_per_seat": -10}).status_code == 400
    assert client.post("/routes", json={**ROUTE, "fare_per_seat": "1800"}).status_code == 400
    assert client.post("/routes", json={**ROUTE, "total_seats": 0}).status_code == 400
    assert client.post("/routes", json={**ROUTE, "total_seats": 2.5}).status_code == 400


def test_list_and_get_routes(client):
    route = _make_route(client)
    assert client.get("/routes").get_json() == [route]
    assert client.get(f"/routes/{route['id']}").get_json() == route
    assert client.get("/routes/999").status_code == 404


def test_search_routes_requires_all_params(client):
    _make_route(client)
    resp = client.get("/routes/search?origin=Lahore&destination=Islamabad")
    assert resp.status_code == 400
    assert "missing" in resp.get_json()["error"]


def test_search_routes_matches_and_filters(client):
    _make_route(client)
    _make_route(client, name="Faisal Movers", destination="Murree")
    resp = client.get(
        "/routes/search?origin=Lahore&destination=Islamabad&date=2026-12-20"
    )
    assert resp.status_code == 200
    found = resp.get_json()
    assert len(found) == 1
    assert found[0]["name"] == "Daewoo Express"
    resp = client.get(
        "/routes/search?origin=Lahore&destination=Islamabad&date=2026-12-21"
    )
    assert resp.get_json() == []


def test_seat_map_starts_all_free(client):
    route = _make_route(client)
    seats = client.get(f"/routes/{route['id']}/seats").get_json()
    assert [s["seat_number"] for s in seats] == [1, 2, 3, 4]
    assert all(s["status"] == "free" for s in seats)
    assert client.get("/routes/999/seats").status_code == 404


def test_book_seat_charges_fare_and_marks_booked(client):
    route = _make_route(client)
    resp = _book(client, route["id"], seat=2)
    assert resp.status_code == 201
    booking = resp.get_json()
    assert booking["fare"] == 1800
    assert booking["status"] == "confirmed"
    assert booking["seat_number"] == 2
    seats = client.get(f"/routes/{route['id']}/seats").get_json()
    assert seats[1]["status"] == "booked"


def test_book_rejects_unknown_route_and_bad_seat(client):
    assert _book(client, 999).status_code == 404
    route = _make_route(client)
    assert _book(client, route["id"], seat=0).status_code == 400
    assert _book(client, route["id"], seat=5).status_code == 400
    assert _book(client, route["id"], seat=2.5).status_code == 400
    resp = client.post(
        "/bookings",
        json={"route_id": route["id"], "passenger_name": "  ", "seat_number": 1},
    )
    assert resp.status_code == 400


def test_double_booking_rejected_with_409(client):
    route = _make_route(client)
    assert _book(client, route["id"], seat=2).status_code == 201
    resp = _book(client, route["id"], name="Hamza", seat=2)
    assert resp.status_code == 409
    assert "already booked" in resp.get_json()["error"]


def test_cancel_frees_seat_and_allows_rebooking(client):
    route = _make_route(client)
    booking = _book(client, route["id"], seat=2).get_json()
    resp = client.post(f"/bookings/{booking['id']}/cancel")
    assert resp.status_code == 200
    assert resp.get_json()["status"] == "cancelled"
    seats = client.get(f"/routes/{route['id']}/seats").get_json()
    assert seats[1]["status"] == "free"
    rebooked = _book(client, route["id"], name="Hamza", seat=2)
    assert rebooked.status_code == 201
    assert rebooked.get_json()["status"] == "confirmed"


def test_cancel_twice_rejected_and_delete_cancels(client):
    route = _make_route(client)
    booking = _book(client, route["id"], seat=1).get_json()
    assert client.post(f"/bookings/{booking['id']}/cancel").status_code == 200
    resp = client.post(f"/bookings/{booking['id']}/cancel")
    assert resp.status_code == 409
    booking2 = _book(client, route["id"], seat=2).get_json()
    resp = client.delete(f"/bookings/{booking2['id']}")
    assert resp.status_code == 200
    assert resp.get_json()["status"] == "cancelled"
    assert client.post("/bookings/999/cancel").status_code == 404
    assert client.get("/bookings/999").status_code == 404


def test_list_bookings_filter_by_route(client):
    r1 = _make_route(client)
    r2 = _make_route(client, name="Faisal Movers", destination="Murree")
    _book(client, r1["id"], seat=1)
    _book(client, r2["id"], seat=1)
    all_bookings = client.get("/bookings").get_json()
    assert len(all_bookings) == 2
    filtered = client.get(f"/bookings?route_id={r1['id']}").get_json()
    assert len(filtered) == 1
    assert filtered[0]["route_id"] == r1["id"]


def test_revenue_counts_confirmed_only(client):
    route = _make_route(client)
    assert client.get("/routes/999/revenue").status_code == 404
    assert client.get(f"/routes/{route['id']}/revenue").get_json() == {
        "route_id": route["id"],
        "confirmed_bookings": 0,
        "total_fare": 0,
    }
    b1 = _book(client, route["id"], seat=1).get_json()
    _book(client, route["id"], seat=2)
    client.post(f"/bookings/{b1['id']}/cancel")
    revenue = client.get(f"/routes/{route['id']}/revenue").get_json()
    assert revenue == {
        "route_id": route["id"],
        "confirmed_bookings": 1,
        "total_fare": 1800,
    }
