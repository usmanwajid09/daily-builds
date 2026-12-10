"""Tests for bike_rental_api, using Flask's test client."""
import pytest

from bike_rental_api.app import create_app, rental_charge


@pytest.fixture
def client():
    app = create_app()
    app.config["TESTING"] = True
    return app.test_client()


def _bike(client, name="City Cruiser", **over):
    payload = {"name": name, "type": "city", "hourly_rate": 5.0, **over}
    resp = client.post("/bikes", json=payload)
    assert resp.status_code == 201, resp.get_json()
    return resp.get_json()


def _rent(client, bike_id, **over):
    payload = {"bike_id": bike_id, "customer_name": "Usman", **over}
    return client.post("/rentals", json=payload)


def test_create_bike(client):
    bike = _bike(client)
    assert bike["status"] == "available" and bike["hourly_rate"] == 5.0
    assert client.get("/bikes/1").get_json() == bike
    assert len(client.get("/bikes").get_json()) == 1


def test_bike_validation_and_duplicate(client):
    for payload in ({}, {"name": "X"}, {"name": "X", "hourly_rate": 0},
                    {"name": "X", "hourly_rate": -1},
                    {"name": "X", "hourly_rate": "5"},
                    {"name": "X", "hourly_rate": 5, "type": "rocket"}):
        assert client.post("/bikes", json=payload).status_code == 400, payload
    assert client.post("/bikes", json="nope").status_code == 400
    _bike(client)
    assert client.post("/bikes", json={"name": "city cruiser",
                                       "hourly_rate": 3}).status_code == 409
    assert client.get("/bikes/99").status_code == 404


def test_rental_charge_rounds_up():
    assert rental_charge(5.0, 2) == 10.0
    assert rental_charge(5.0, 2.5) == 15.0
    assert rental_charge(4.5, 0.2) == 4.5


def test_rent_bike(client):
    bike = _bike(client)
    resp = _rent(client, bike["id"])
    assert resp.status_code == 201
    rental = resp.get_json()
    assert rental["status"] == "active" and rental["charge"] is None
    assert client.get(f"/bikes/{bike['id']}").get_json()["status"] == "rented"
    assert client.get(f"/rentals/{rental['id']}").get_json() == rental


def test_rent_unavailable_conflict(client):
    bike = _bike(client)
    assert _rent(client, bike["id"]).status_code == 201
    clash = _rent(client, bike["id"], customer_name="Hamza")
    assert clash.status_code == 409
    assert "error" in clash.get_json()


def test_rent_validation(client):
    bike = _bike(client)
    assert _rent(client, bike["id"], customer_name="").status_code == 400
    assert _rent(client, "1").status_code == 400
    assert _rent(client, 99).status_code == 404
    assert client.post("/rentals", json="nope").status_code == 400
    assert client.get("/rentals/99").status_code == 404


def test_return_charges_by_hours(client):
    bike = _bike(client)
    rental = _rent(client, bike["id"]).get_json()
    returned = client.post(f"/rentals/{rental['id']}/return",
                           json={"hours": 2.5})
    assert returned.status_code == 200
    body = returned.get_json()
    assert body["status"] == "returned" and body["charge"] == 15.0
    assert client.get(f"/bikes/{bike['id']}").get_json()["status"] == "available"


def test_return_validation_and_double_return(client):
    bike = _bike(client)
    rental = _rent(client, bike["id"]).get_json()
    for payload in ({}, {"hours": 0}, {"hours": -1}, {"hours": "2"},
                    {"hours": 10000}):
        assert client.post(f"/rentals/{rental['id']}/return",
                           json=payload).status_code == 400, payload
    assert client.post("/rentals/99/return",
                       json={"hours": 1}).status_code == 404
    client.post(f"/rentals/{rental['id']}/return", json={"hours": 1})
    assert client.post(f"/rentals/{rental['id']}/return",
                       json={"hours": 1}).status_code == 409


def test_bike_available_again_after_return(client):
    bike = _bike(client)
    rental = _rent(client, bike["id"]).get_json()
    client.post(f"/rentals/{rental['id']}/return", json={"hours": 1})
    assert _rent(client, bike["id"], customer_name="Hamza").status_code == 201


def test_list_available(client):
    first = _bike(client)
    _bike(client, "Trail Blazer", type="mountain", hourly_rate=7.0)
    _rent(client, first["id"])
    available = client.get("/bikes/available").get_json()
    assert [b["name"] for b in available] == ["Trail Blazer"]
    rented = client.get("/bikes?status=rented").get_json()
    assert [b["name"] for b in rented] == ["City Cruiser"]
    assert client.get("/bikes?status=nope").status_code == 400


def test_list_rentals_filter(client):
    bike = _bike(client)
    rental = _rent(client, bike["id"]).get_json()
    assert len(client.get("/rentals?status=active").get_json()) == 1
    client.post(f"/rentals/{rental['id']}/return", json={"hours": 1})
    assert len(client.get("/rentals?status=returned").get_json()) == 1
    assert client.get("/rentals?status=nope").status_code == 400


def test_summary_revenue(client):
    first = _bike(client)
    second = _bike(client, "Trail Blazer", type="mountain", hourly_rate=7.0)
    rental = _rent(client, first["id"]).get_json()
    _rent(client, second["id"], customer_name="Hamza")
    client.post(f"/rentals/{rental['id']}/return", json={"hours": 3})
    summary = client.get("/summary").get_json()
    assert summary == {"bikes_total": 2, "bikes_available": 1,
                       "active_rentals": 1, "completed_rentals": 1,
                       "revenue": 15.0}
