import os,sys; sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
import pytest
from flower_shop_api.flower_shop_api import create_app


@pytest.fixture()
def client():
    c = create_app().test_client()
    c.post("/bouquets", json={"name": "Rose Dozen", "flower": "rose",
           "stems": 12, "price": 45, "stock": 10})
    c.post("/bouquets", json={"name": "Tulip Bunch", "flower": "tulip",
           "stems": 8, "price": 30, "stock": 5})
    return c


def order(client, **kw):
    payload = {"bouquet_id": 1, "customer": "Usman", "recipient": "Ayesha",
               "quantity": 2, "delivery_date": "2026-12-21",
               "occasion": "anniversary"}
    payload.update(kw)
    return client.post("/orders", json=payload)


def test_create_and_get_bouquet(client):
    b = client.get("/bouquets/1").get_json()
    assert b["stems"] == 12 and b["stock"] == 10 and b["price"] == 45.0


def test_bouquet_validation(client):
    base = {"name": "Lily Pot", "flower": "lily", "stems": 5, "price": 25}
    for bad in ({"name": ""}, {"flower": " "}, {"stems": 0},
                {"stems": True}, {"price": 0}, {"stock": -1}):
        assert client.post("/bouquets", json={**base, **bad}).status_code == 400, bad
    assert client.get("/bouquets/99").status_code == 404


def test_duplicate_bouquet_name_409(client):
    r = client.post("/bouquets", json={"name": "rose dozen", "flower": "rose",
                    "stems": 6, "price": 20})
    assert r.status_code == 409


def test_list_bouquets_filter(client):
    names = [b["name"] for b in
             client.get("/bouquets?flower=TULIP").get_json()["bouquets"]]
    assert names == ["Tulip Bunch"]
    assert len(client.get("/bouquets?max_price=40").get_json()["bouquets"]) == 1
    order(client, bouquet_id=2, quantity=5)
    in_stock = [b["name"] for b in
                client.get("/bouquets?in_stock=true").get_json()["bouquets"]]
    assert in_stock == ["Rose Dozen"]


def test_order_total_free_delivery(client):
    o = order(client).get_json()
    assert o["subtotal"] == 90.0 and o["delivery_fee"] == 0.0
    assert o["total"] == 90.0 and o["status"] == "confirmed"
    assert client.get("/bouquets/1").get_json()["stock"] == 8


def test_order_delivery_fee_below_threshold(client):
    o = order(client, bouquet_id=2, quantity=1).get_json()
    assert o["subtotal"] == 30.0 and o["delivery_fee"] == 6.0
    assert o["total"] == 36.0


def test_order_recipient_defaults_to_customer(client):
    o = client.post("/orders", json={"bouquet_id": 2, "customer": "Ali",
                    "delivery_date": "2026-12-21"}).get_json()
    assert o["recipient"] == "Ali" and o["quantity"] == 1
    assert o["occasion"] == "just_because"


def test_order_validation(client):
    assert order(client, customer="").status_code == 400
    assert order(client, recipient=" ").status_code == 400
    assert order(client, bouquet_id="1").status_code == 400
    assert order(client, bouquet_id=99).status_code == 404
    assert order(client, quantity=0).status_code == 400
    assert order(client, delivery_date="21/12/2026").status_code == 400
    assert order(client, occasion="graduation").status_code == 400


def test_oversell_409(client):
    assert order(client, bouquet_id=2, quantity=6).status_code == 409
    order(client, bouquet_id=2, quantity=5)
    assert order(client, bouquet_id=2, quantity=1).status_code == 409
    assert client.get("/bouquets/2").get_json()["stock"] == 0


def test_restock(client):
    order(client, bouquet_id=2, quantity=5)
    b = client.post("/bouquets/2/restock", json={"quantity": 4}).get_json()
    assert b["stock"] == 4
    assert order(client, bouquet_id=2, quantity=4).status_code == 201
    assert client.post("/bouquets/2/restock",
                       json={"quantity": 0}).status_code == 400
    assert client.post("/bouquets/99/restock",
                       json={"quantity": 1}).status_code == 404


def test_cancel_restores_stock(client):
    order(client, bouquet_id=2, quantity=5)
    assert client.post("/orders/1/cancel").get_json()["status"] == "cancelled"
    assert client.get("/bouquets/2").get_json()["stock"] == 5
    assert order(client, bouquet_id=2, quantity=5).status_code == 201


def test_cancel_errors(client):
    order(client)
    client.post("/orders/1/cancel")
    assert client.post("/orders/1/cancel").status_code == 409
    assert client.post("/orders/99/cancel").status_code == 404
    assert client.get("/orders/99").status_code == 404


def test_revenue(client):
    order(client)
    order(client, bouquet_id=2, customer="Ali", quantity=3,
          occasion="birthday")
    rev = client.get("/revenue").get_json()
    assert rev["total_revenue"] == 180.0 and rev["delivery_fees"] == 0.0
    assert rev["bouquets_sold"] == 5 and rev["stems_sold"] == 48
    assert rev["by_bouquet"] == {"1": 90.0, "2": 90.0}
    assert rev["by_occasion"] == {"anniversary": 90.0, "birthday": 90.0}


def test_revenue_excludes_cancelled_and_list_filter(client):
    order(client)
    order(client, bouquet_id=2, customer="Ali", quantity=1,
          occasion="birthday")
    client.post("/orders/1/cancel")
    rev = client.get("/revenue").get_json()
    assert rev["total_revenue"] == 36.0 and rev["delivery_fees"] == 6.0
    items = client.get("/orders?occasion=birthday").get_json()["orders"]
    assert len(items) == 1 and items[0]["customer"] == "Ali"
