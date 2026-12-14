"""Tests for the comic_book_api Flask app, using Flask's test client."""
import pytest

from comic_book_api.comic_book_api import create_app


@pytest.fixture
def client():
    app = create_app()
    app.config["TESTING"] = True
    return app.test_client()


def _customer(client, name="Usman"):
    resp = client.post("/customers", json={"name": name})
    assert resp.status_code == 201, resp.get_json()
    return resp.get_json()


def _subscribe(client, customer_id, series="Batman"):
    resp = client.post("/subscriptions",
                       json={"customer_id": customer_id, "series": series})
    assert resp.status_code == 201, resp.get_json()
    return resp.get_json()


def test_catalogue_and_fetch_issue(client):
    resp = client.post("/comics", json={"series": "Batman", "issue_number": 7,
                                        "price": 850, "shelf_stock": 4})
    assert resp.status_code == 201
    comic = resp.get_json()
    assert client.get(f"/comics/{comic['id']}").get_json() == comic
    assert len(client.get("/comics?series=bat").get_json()) == 1
    assert client.get("/comics?series=Spider").get_json() == []


def test_issue_validation_and_duplicate(client):
    base = {"series": "Batman", "issue_number": 7, "price": 850}
    for payload in ({**base, "series": " "}, {**base, "issue_number": 0},
                    {**base, "issue_number": "7"}, {**base, "price": -1},
                    {**base, "shelf_stock": -2}):
        assert client.post("/comics", json=payload).status_code == 400, payload
    client.post("/comics", json=base)
    assert client.post("/comics", json={**base, "series": "batman"}).status_code == 409


def test_customer_validation_and_duplicate(client):
    _customer(client)
    assert client.post("/customers", json={"name": "usman"}).status_code == 409
    assert client.post("/customers", json={"name": " "}).status_code == 400
    assert client.post("/customers",
                       json={"name": "Hamza", "email": "nope"}).status_code == 400
    assert client.get("/customers/99").status_code == 404


def test_subscribe_and_pull_list(client):
    customer = _customer(client)
    _subscribe(client, customer["id"], "Batman")
    _subscribe(client, customer["id"], "Spider-Man")
    pull = client.get(f"/customers/{customer['id']}/pull-list").get_json()
    assert pull["subscriptions"] == ["Batman", "Spider-Man"]
    assert pull["awaiting_pickup"] == []


def test_subscription_validation(client):
    customer = _customer(client)
    _subscribe(client, customer["id"])
    assert client.post("/subscriptions", json={
        "customer_id": customer["id"], "series": "batman"}).status_code == 409
    assert client.post("/subscriptions", json={
        "customer_id": 99, "series": "X-Men"}).status_code == 404
    assert client.post("/subscriptions", json={
        "customer_id": "1", "series": "X-Men"}).status_code == 400
    assert client.post("/subscriptions", json={
        "customer_id": customer["id"], "series": " "}).status_code == 400
    assert client.get("/customers/99/pull-list").status_code == 404


def test_unsubscribe(client):
    customer = _customer(client)
    sub = _subscribe(client, customer["id"])
    assert client.delete(f"/subscriptions/{sub['id']}").status_code == 200
    assert client.delete(f"/subscriptions/{sub['id']}").status_code == 404
    pull = client.get(f"/customers/{customer['id']}/pull-list").get_json()
    assert pull["subscriptions"] == []


def test_arrival_generates_pull_copies(client):
    first, second = _customer(client), _customer(client, "Hamza")
    _subscribe(client, first["id"])
    _subscribe(client, second["id"])
    resp = client.post("/arrivals", json={"series": "Batman", "issue_number": 8,
                                          "price": 850, "copies": 5})
    assert resp.status_code == 201
    body = resp.get_json()
    assert len(body["pull_copies"]) == 2
    assert body["comic"]["shelf_stock"] == 3
    assert all(p["status"] == "awaiting_pickup" for p in body["pull_copies"])
    pull = client.get(f"/customers/{first['id']}/pull-list").get_json()
    assert len(pull["awaiting_pickup"]) == 1


def test_arrival_without_subscribers_goes_to_shelf(client):
    body = client.post("/arrivals", json={"series": "X-Men", "issue_number": 1,
                                          "price": 700, "copies": 4}).get_json()
    assert body["pull_copies"] == []
    assert body["comic"]["shelf_stock"] == 4


def test_arrival_conflicts(client):
    first, second = _customer(client), _customer(client, "Hamza")
    _subscribe(client, first["id"])
    _subscribe(client, second["id"])
    # Fewer copies than subscribers.
    assert client.post("/arrivals", json={"series": "Batman", "issue_number": 8,
                                          "price": 850, "copies": 1}).status_code == 409
    client.post("/arrivals", json={"series": "Batman", "issue_number": 8,
                                   "price": 850, "copies": 3})
    # Same issue arriving twice.
    assert client.post("/arrivals", json={"series": "Batman", "issue_number": 8,
                                          "price": 850, "copies": 3}).status_code == 409


def test_arrival_validation(client):
    base = {"series": "Batman", "issue_number": 8, "price": 850, "copies": 3}
    for payload in ({**base, "copies": 0}, {**base, "copies": -1},
                    {**base, "issue_number": 0}, {**base, "price": "850"}):
        assert client.post("/arrivals", json=payload).status_code == 400, payload


def test_pickup_flow(client):
    customer = _customer(client)
    _subscribe(client, customer["id"])
    arrival = client.post("/arrivals", json={"series": "Batman", "issue_number": 8,
                                             "price": 850, "copies": 2}).get_json()
    copy = arrival["pull_copies"][0]
    picked = client.post(f"/pull-copies/{copy['id']}/pickup").get_json()
    assert picked["status"] == "picked_up"
    assert client.post(f"/pull-copies/{copy['id']}/pickup").status_code == 409
    assert client.post("/pull-copies/99/pickup").status_code == 404
    assert client.get("/pull-copies?status=awaiting_pickup").get_json() == []
    assert len(client.get(
        f"/pull-copies?customer_id={customer['id']}").get_json()) == 1
    assert client.get("/pull-copies?status=lost").status_code == 400
    assert client.get("/pull-copies?customer_id=x").status_code == 400


def test_walk_in_sale_from_shelf(client):
    comic = client.post("/comics", json={"series": "Batman", "issue_number": 7,
                                         "price": 850, "shelf_stock": 2}).get_json()
    body = client.post(f"/comics/{comic['id']}/sell",
                       json={"quantity": 2}).get_json()
    assert body["total"] == 1700
    assert body["comic"]["shelf_stock"] == 0
    assert client.post(f"/comics/{comic['id']}/sell",
                       json={"quantity": 1}).status_code == 409
    assert client.post("/comics/99/sell", json={}).status_code == 404
    assert client.post(f"/comics/{comic['id']}/sell",
                       json={"quantity": 0}).status_code == 400


def test_pull_copies_do_not_reduce_shelf_below_zero(client):
    customer = _customer(client)
    _subscribe(client, customer["id"])
    body = client.post("/arrivals", json={"series": "Batman", "issue_number": 8,
                                          "price": 850, "copies": 1}).get_json()
    assert body["comic"]["shelf_stock"] == 0
    assert len(body["pull_copies"]) == 1
