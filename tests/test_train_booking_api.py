"""Tests for the train_booking_api Flask app, using Flask's test client."""
import pytest

from train_booking_api.app import create_app


@pytest.fixture
def client():
    app = create_app()
    app.config["TESTING"] = True
    return app.test_client()


TRAIN = {
    "name": "Green Line Express",
    "origin": "Lahore",
    "destination": "Karachi",
    "date": "2026-12-20",
    "fare_per_seat": 2500,
    "total_seats": 3,
}


def _make_train(client, **overrides):
    payload = {**TRAIN, **overrides}
    resp = client.post("/trains", json=payload)
    assert resp.status_code == 201
    return resp.get_json()


def _book(client, train_id, name="Usman Wajid", seat=1):
    return client.post(
        "/bookings",
        json={"train_id": train_id, "passenger_name": name, "seat_number": seat},
    )


def test_create_train_returns_201_with_id(client):
    resp = client.post("/trains", json=TRAIN)
    assert resp.status_code == 201
    assert resp.get_json() == {"id": 1, **TRAIN}


def test_create_train_rejects_bad_date(client):
    resp = client.post("/trains", json={**TRAIN, "date": "20/12/2026"})
    assert resp.status_code == 400
    assert "date" in resp.get_json()["error"]
    resp = client.post("/trains", json={**TRAIN, "date": "2026-02-30"})
    assert resp.status_code == 400


def test_create_train_rejects_non_positive_fare_and_seats(client):
    assert client.post("/trains", json={**TRAIN, "fare_per_seat": 0}).status_code == 400
    assert client.post("/trains", json={**TRAIN, "fare_per_seat": -5}).status_code == 400
    assert client.post("/trains", json={**TRAIN, "total_seats": 0}).status_code == 400
    assert client.post("/trains", json={**TRAIN, "total_seats": 2.5}).status_code == 400


def test_list_and_get_trains(client):
    train = _make_train(client)
    assert client.get("/trains").get_json() == [train]
    assert client.get(f"/trains/{train['id']}").get_json() == train
    assert client.get("/trains/999").status_code == 404


def test_search_trains_requires_all_params(client):
    _make_train(client)
    resp = client.get("/trains/search?origin=Lahore&destination=Karachi")
    assert resp.status_code == 400
    assert "missing" in resp.get_json()["error"]


def test_search_trains_matches_and_filters(client):
    _make_train(client)
    _make_train(client, name="Karakoram Express", destination="Rawalpindi")
    resp = client.get(
        "/trains/search?origin=Lahore&destination=Karachi&date=2026-12-20"
    )
    assert resp.status_code == 200
    found = resp.get_json()
    assert len(found) == 1
    assert found[0]["name"] == "Green Line Express"
    resp = client.get(
        "/trains/search?origin=Lahore&destination=Karachi&date=2026-12-21"
    )
    assert resp.get_json() == []


def test_seat_map_starts_all_free(client):
    train = _make_train(client)
    seats = client.get(f"/trains/{train['id']}/seats").get_json()
    assert [s["seat_number"] for s in seats] == [1, 2, 3]
    assert all(s["status"] == "free" for s in seats)
    assert client.get("/trains/999/seats").status_code == 404


def test_book_seat_charges_fare_and_marks_booked(client):
    train = _make_train(client)
    resp = _book(client, train["id"], seat=2)
    assert resp.status_code == 201
    booking = resp.get_json()
    assert booking["fare"] == 2500
    assert booking["status"] == "confirmed"
    assert booking["seat_number"] == 2
    seats = client.get(f"/trains/{train['id']}/seats").get_json()
    assert seats[1]["status"] == "booked"


def test_book_rejects_unknown_train_and_bad_seat(client):
    assert _book(client, 999).status_code == 404
    train = _make_train(client)
    assert _book(client, train["id"], seat=0).status_code == 400
    assert _book(client, train["id"], seat=4).status_code == 400
    assert _book(client, train["id"], seat=2.5).status_code == 400


def test_double_booking_rejected_with_409(client):
    train = _make_train(client)
    assert _book(client, train["id"], seat=1).status_code == 201
    resp = _book(client, train["id"], name="Hamza", seat=1)
    assert resp.status_code == 409
    assert "already booked" in resp.get_json()["error"]


def test_cancel_frees_seat_and_allows_rebooking(client):
    train = _make_train(client)
    booking = _book(client, train["id"], seat=1).get_json()
    resp = client.post(f"/bookings/{booking['id']}/cancel")
    assert resp.status_code == 200
    assert resp.get_json()["status"] == "cancelled"
    seats = client.get(f"/trains/{train['id']}/seats").get_json()
    assert seats[0]["status"] == "free"
    rebooked = _book(client, train["id"], name="Hamza", seat=1)
    assert rebooked.status_code == 201
    assert rebooked.get_json()["status"] == "confirmed"


def test_cancel_twice_rejected_and_delete_cancels(client):
    train = _make_train(client)
    booking = _book(client, train["id"], seat=1).get_json()
    assert client.post(f"/bookings/{booking['id']}/cancel").status_code == 200
    resp = client.post(f"/bookings/{booking['id']}/cancel")
    assert resp.status_code == 409
    booking2 = _book(client, train["id"], seat=2).get_json()
    resp = client.delete(f"/bookings/{booking2['id']}")
    assert resp.status_code == 200
    assert resp.get_json()["status"] == "cancelled"
    assert client.post("/bookings/999/cancel").status_code == 404


def test_list_bookings_filter_by_train(client):
    t1 = _make_train(client)
    t2 = _make_train(client, name="Karakoram Express", destination="Rawalpindi")
    _book(client, t1["id"], seat=1)
    _book(client, t2["id"], seat=1)
    all_bookings = client.get("/bookings").get_json()
    assert len(all_bookings) == 2
    filtered = client.get(f"/bookings?train_id={t1['id']}").get_json()
    assert len(filtered) == 1
    assert filtered[0]["train_id"] == t1["id"]
