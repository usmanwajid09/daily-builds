"""Tests for farmers_market_api, using Flask's test client."""
import pytest

from farmers_market_api.app import create_app, is_low_stock


@pytest.fixture
def client():
    app = create_app()
    app.config["TESTING"] = True
    return app.test_client()


def _stall(client, name="Green Acres"):
    resp = client.post("/stalls", json={"name": name, "vendor": "Ali"})
    assert resp.status_code == 201, resp.get_json()
    return resp.get_json()


def _product(client, stall_id, **over):
    payload = {"name": "Apples", "price": 2.5, "stock": 20, **over}
    return client.post(f"/stalls/{stall_id}/products", json=payload)


def test_create_stall(client):
    stall = _stall(client)
    assert stall == {"id": 1, "name": "Green Acres", "vendor": "Ali"}
    assert client.get("/stalls/1").get_json() == stall
    assert len(client.get("/stalls").get_json()) == 1


def test_stall_validation_and_duplicate(client):
    assert client.post("/stalls", json={"name": "X"}).status_code == 400
    assert client.post("/stalls",
                       json={"name": " ", "vendor": "Ali"}).status_code == 400
    assert client.post("/stalls", json="nope").status_code == 400
    _stall(client)
    assert client.post("/stalls", json={"name": "green acres",
                                        "vendor": "Bo"}).status_code == 409
    assert client.get("/stalls/99").status_code == 404


def test_add_product(client):
    stall = _stall(client)
    resp = _product(client, stall["id"])
    assert resp.status_code == 201
    product = resp.get_json()
    assert product["price"] == 2.5 and product["stock"] == 20
    assert client.get(f"/products/{product['id']}").get_json() == product
    assert len(client.get(f"/products?stall_id={stall['id']}").get_json()) == 1
    assert client.get("/products?stall_id=x").status_code == 400


def test_product_validation(client):
    stall = _stall(client)
    for over in ({"name": ""}, {"price": 0}, {"price": -1},
                 {"price": "2"}, {"stock": -1}, {"stock": 1.5}):
        assert _product(client, stall["id"], **over).status_code == 400, over
    assert _product(client, 99).status_code == 404
    assert client.get("/products/99").status_code == 404


def test_duplicate_product_same_stall_only(client):
    first, other = _stall(client), _stall(client, "Honey Pot")
    assert _product(client, first["id"]).status_code == 201
    assert _product(client, first["id"], name="apples").status_code == 409
    assert _product(client, other["id"]).status_code == 201


def test_sell_decrements_and_totals(client):
    stall = _stall(client)
    product = _product(client, stall["id"]).get_json()
    sale = client.post(f"/products/{product['id']}/sell",
                       json={"quantity": 6})
    assert sale.status_code == 200
    body = sale.get_json()
    assert body["stock"] == 14 and body["quantity_sold"] == 6
    assert body["sale_total"] == 15.0


def test_oversell_rejected(client):
    stall = _stall(client)
    product = _product(client, stall["id"], stock=3).get_json()
    resp = client.post(f"/products/{product['id']}/sell",
                       json={"quantity": 4})
    assert resp.status_code == 409
    assert client.get(f"/products/{product['id']}").get_json()["stock"] == 3


def test_sell_validation(client):
    stall = _stall(client)
    product = _product(client, stall["id"]).get_json()
    for payload in ({}, {"quantity": 0}, {"quantity": -2},
                    {"quantity": 1.5}, {"quantity": "2"}):
        assert client.post(f"/products/{product['id']}/sell",
                           json=payload).status_code == 400, payload
    assert client.post("/products/99/sell",
                       json={"quantity": 1}).status_code == 404


def test_restock(client):
    stall = _stall(client)
    product = _product(client, stall["id"], stock=2).get_json()
    resp = client.post(f"/products/{product['id']}/restock",
                       json={"quantity": 10})
    assert resp.get_json()["stock"] == 12
    assert client.post(f"/products/{product['id']}/restock",
                       json={"quantity": 0}).status_code == 400
    assert client.post("/products/99/restock",
                       json={"quantity": 1}).status_code == 404


def test_is_low_stock_helper():
    assert is_low_stock(5) is True
    assert is_low_stock(6) is False
    assert is_low_stock(0, threshold=0) is True


def test_low_stock_list(client):
    stall = _stall(client)
    _product(client, stall["id"])  # 20 apples
    _product(client, stall["id"], name="Eggs", price=4.0, stock=3)
    _product(client, stall["id"], name="Honey", price=8.0, stock=5)
    low = client.get("/low-stock").get_json()
    assert [p["name"] for p in low] == ["Eggs", "Honey"]
    assert [p["name"] for p in
            client.get("/low-stock?threshold=3").get_json()] == ["Eggs"]
    assert client.get("/low-stock?threshold=-1").status_code == 400
    assert client.get("/low-stock?threshold=x").status_code == 400


def test_summary_revenue(client):
    stall = _stall(client)
    apples = _product(client, stall["id"]).get_json()
    eggs = _product(client, stall["id"], name="Eggs", price=4.0,
                    stock=10).get_json()
    client.post(f"/products/{apples['id']}/sell", json={"quantity": 4})
    client.post(f"/products/{eggs['id']}/sell", json={"quantity": 2})
    summary = client.get("/summary").get_json()
    assert summary == {"stalls": 1, "products": 2, "total_stock": 24,
                       "units_sold": 6, "revenue": 18.0}
