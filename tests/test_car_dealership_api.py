"""Tests for car_dealership_api, using Flask's test client."""
import pytest

from car_dealership_api.app import create_app


@pytest.fixture
def client():
    app = create_app()
    app.config["TESTING"] = True
    return app.test_client()


def _car(client, **over):
    payload = {"make": "Toyota", "model": "Corolla", "year": 2022,
               "price": 18500, "mileage": 32000, **over}
    return client.post("/cars", json=payload)


def _drive(client, car_id, **over):
    payload = {"customer": "Omar", "slot": "Sat 10:00", **over}
    return client.post(f"/cars/{car_id}/test-drives", json=payload)


def test_add_and_fetch_car(client):
    resp = _car(client)
    assert resp.status_code == 201
    car = resp.get_json()
    assert car["status"] == "available" and car["buyer"] is None
    assert client.get(f"/cars/{car['id']}").get_json() == car
    assert client.get("/cars/99").status_code == 404


def test_add_car_validation(client):
    assert _car(client, make="").status_code == 400
    assert _car(client, model=None).status_code == 400
    assert _car(client, year=1800).status_code == 400
    assert _car(client, year="2022").status_code == 400
    assert _car(client, price=0).status_code == 400
    assert _car(client, price="cheap").status_code == 400
    assert _car(client, mileage=-1).status_code == 400
    assert client.post("/cars", json="nope").status_code == 400


def test_book_test_drive(client):
    car = _car(client).get_json()
    resp = _drive(client, car["id"])
    assert resp.status_code == 201
    booking = resp.get_json()
    assert booking["status"] == "booked" and booking["car_id"] == car["id"]


def test_slot_conflict_guard(client):
    car = _car(client).get_json()
    _drive(client, car["id"])
    assert _drive(client, car["id"], customer="Lena").status_code == 409
    # A different slot, and the same slot on another car, are both fine.
    assert _drive(client, car["id"], slot="Sat 11:00").status_code == 201
    other = _car(client, model="Yaris").get_json()
    assert _drive(client, other["id"]).status_code == 201


def test_cancel_frees_slot(client):
    car = _car(client).get_json()
    booking = _drive(client, car["id"]).get_json()
    resp = client.post(f"/test-drives/{booking['id']}/cancel")
    assert resp.get_json()["status"] == "cancelled"
    assert client.post(f"/test-drives/{booking['id']}/cancel").status_code == 409
    assert _drive(client, car["id"], customer="Lena").status_code == 201
    assert client.post("/test-drives/99/cancel").status_code == 404


def test_test_drive_validation(client):
    car = _car(client).get_json()
    assert _drive(client, car["id"], customer=" ").status_code == 400
    assert _drive(client, car["id"], slot="").status_code == 400
    assert _drive(client, 99).status_code == 404


def test_sell_car_defaults_to_asking_price(client):
    car = _car(client).get_json()
    resp = client.post(f"/cars/{car['id']}/sell", json={"buyer": "Omar"})
    assert resp.status_code == 200
    sold = resp.get_json()
    assert sold["status"] == "sold" and sold["sale_price"] == 18500.00
    assert sold["test_drives_cancelled"] == 0


def test_sell_cancels_test_drives(client):
    car = _car(client).get_json()
    _drive(client, car["id"])
    _drive(client, car["id"], slot="Sat 11:00", customer="Lena")
    sold = client.post(f"/cars/{car['id']}/sell",
                       json={"buyer": "Omar", "sale_price": 17950}).get_json()
    assert sold["test_drives_cancelled"] == 2
    drives = client.get(f"/test-drives?car_id={car['id']}").get_json()
    assert all(d["status"] == "cancelled" for d in drives)


def test_sold_car_guards(client):
    car = _car(client).get_json()
    client.post(f"/cars/{car['id']}/sell", json={"buyer": "Omar"})
    assert client.post(f"/cars/{car['id']}/sell",
                       json={"buyer": "Lena"}).status_code == 409
    assert _drive(client, car["id"]).status_code == 409


def test_sell_validation(client):
    car = _car(client).get_json()
    assert client.post(f"/cars/{car['id']}/sell", json={}).status_code == 400
    assert client.post(f"/cars/{car['id']}/sell",
                       json={"buyer": "Omar", "sale_price": -5}).status_code == 400
    assert client.post("/cars/99/sell", json={"buyer": "Omar"}).status_code == 404


def test_list_cars_filters(client):
    _car(client)
    second = _car(client, make="Honda", model="Civic").get_json()
    client.post(f"/cars/{second['id']}/sell", json={"buyer": "Omar"})
    available = client.get("/cars?status=available").get_json()
    assert [c["make"] for c in available] == ["Toyota"]
    hondas = client.get("/cars?make=honda").get_json()
    assert [c["model"] for c in hondas] == ["Civic"]
    assert client.get("/cars?status=nope").status_code == 400


def test_list_test_drives_filters(client):
    car = _car(client).get_json()
    _drive(client, car["id"])
    booked = client.get("/test-drives?status=booked").get_json()
    assert len(booked) == 1
    assert client.get("/test-drives?car_id=abc").status_code == 400
    assert client.get("/test-drives?status=nope").status_code == 400


def test_revenue(client):
    first = _car(client).get_json()
    second = _car(client, model="Yaris", price=12000).get_json()
    _car(client, make="Honda", model="Civic", price=15000)
    client.post(f"/cars/{first['id']}/sell",
                json={"buyer": "Omar", "sale_price": 17950})
    client.post(f"/cars/{second['id']}/sell", json={"buyer": "Lena"})
    assert client.get("/revenue").get_json() == {
        "cars_in_stock": 1, "cars_sold": 2, "revenue": 29950.00}
