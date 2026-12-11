"""Tests for plant_nursery_api, using Flask's test client."""
import pytest

from plant_nursery_api.app import create_app


@pytest.fixture
def client():
    app = create_app()
    app.config["TESTING"] = True
    return app.test_client()


def _plant(client, name="Rose bush", **over):
    payload = {"name": name, "price": 12.50, "stock": 8, **over}
    return client.post("/plants", json=payload)


def _order(client, items, customer="Mia"):
    return client.post("/orders", json={"customer": customer, "items": items})


def test_add_and_fetch_plant(client):
    resp = _plant(client)
    assert resp.status_code == 201
    plant = resp.get_json()
    assert client.get(f"/plants/{plant['id']}").get_json() == plant
    assert client.get("/plants/99").status_code == 404


def test_add_plant_validation_and_duplicate(client):
    assert _plant(client, name=" ").status_code == 400
    assert _plant(client, price=0).status_code == 400
    assert _plant(client, price="free").status_code == 400
    assert _plant(client, stock=-1).status_code == 400
    assert _plant(client, stock=1.5).status_code == 400
    _plant(client)
    assert _plant(client, name="rose bush").status_code == 409


def test_place_order_decrements_stock(client):
    rose = _plant(client).get_json()
    fern = _plant(client, name="Fern", price=6.00, stock=3).get_json()
    resp = _order(client, [{"plant_id": rose["id"], "quantity": 2},
                           {"plant_id": fern["id"], "quantity": 1}])
    assert resp.status_code == 201
    order = resp.get_json()
    assert order["total"] == 31.00 and order["status"] == "placed"
    assert client.get(f"/plants/{rose['id']}").get_json()["stock"] == 6
    assert client.get(f"/plants/{fern['id']}").get_json()["stock"] == 2
    assert client.get(f"/orders/{order['id']}").get_json() == order


def test_oversell_guard_rejects_whole_order(client):
    rose = _plant(client).get_json()
    fern = _plant(client, name="Fern", price=6.00, stock=3).get_json()
    resp = _order(client, [{"plant_id": rose["id"], "quantity": 2},
                           {"plant_id": fern["id"], "quantity": 5}])
    assert resp.status_code == 409
    # Nothing was decremented and no order recorded.
    assert client.get(f"/plants/{rose['id']}").get_json()["stock"] == 8
    assert client.get("/orders").get_json() == []


def test_duplicate_lines_merged_before_stock_check(client):
    fern = _plant(client, name="Fern", price=6.00, stock=3).get_json()
    resp = _order(client, [{"plant_id": fern["id"], "quantity": 2},
                           {"plant_id": fern["id"], "quantity": 2}])
    assert resp.status_code == 409
    ok = _order(client, [{"plant_id": fern["id"], "quantity": 1},
                         {"plant_id": fern["id"], "quantity": 2}])
    assert ok.status_code == 201
    assert ok.get_json()["items"][0]["quantity"] == 3


def test_order_validation(client):
    rose = _plant(client).get_json()
    assert _order(client, []).status_code == 400
    assert _order(client, [{"plant_id": rose["id"],
                            "quantity": 0}]).status_code == 400
    assert _order(client, [{"plant_id": rose["id"]}]).status_code == 400
    assert _order(client, [{"plant_id": 99, "quantity": 1}]).status_code == 404
    assert _order(client, [{"plant_id": rose["id"], "quantity": 1}],
                  customer=" ").status_code == 400
    assert client.get("/orders/99").status_code == 404


def test_cancel_order_restores_stock(client):
    rose = _plant(client).get_json()
    order = _order(client, [{"plant_id": rose["id"], "quantity": 3}]).get_json()
    resp = client.post(f"/orders/{order['id']}/cancel")
    assert resp.get_json()["status"] == "cancelled"
    assert client.get(f"/plants/{rose['id']}").get_json()["stock"] == 8
    assert client.post(f"/orders/{order['id']}/cancel").status_code == 409
    assert client.post("/orders/99/cancel").status_code == 404


def test_restock(client):
    fern = _plant(client, name="Fern", price=6.00, stock=3).get_json()
    resp = client.post(f"/plants/{fern['id']}/restock", json={"quantity": 10})
    assert resp.get_json()["stock"] == 13
    assert client.post(f"/plants/{fern['id']}/restock",
                       json={"quantity": 0}).status_code == 400
    assert client.post("/plants/99/restock",
                       json={"quantity": 1}).status_code == 404


def test_low_stock_listing(client):
    _plant(client)  # 8 in stock
    _plant(client, name="Fern", price=6.00, stock=3)
    _plant(client, name="Tulip", price=4.00, stock=0)
    low = client.get("/low-stock").get_json()
    assert [(p["name"], p["stock"]) for p in low] == [("Tulip", 0),
                                                      ("Fern", 3)]
    assert [p["name"] for p in
            client.get("/low-stock?threshold=0").get_json()] == ["Tulip"]
    assert client.get("/low-stock?threshold=-1").status_code == 400
    assert client.get("/low-stock?threshold=many").status_code == 400


def test_list_plants_in_stock_filter(client):
    _plant(client)
    _plant(client, name="Tulip", price=4.00, stock=0)
    in_stock = client.get("/plants?in_stock=true").get_json()
    assert [p["name"] for p in in_stock] == ["Rose bush"]
    out = client.get("/plants?in_stock=false").get_json()
    assert [p["name"] for p in out] == ["Tulip"]
    assert client.get("/plants?in_stock=maybe").status_code == 400


def test_revenue_excludes_cancelled(client):
    rose = _plant(client).get_json()
    _order(client, [{"plant_id": rose["id"], "quantity": 2}])  # £25
    second = _order(client, [{"plant_id": rose["id"], "quantity": 1}],
                    customer="Noah").get_json()  # £12.50, cancelled below
    client.post(f"/orders/{second['id']}/cancel")
    assert client.get("/revenue").get_json() == {
        "orders": 1, "revenue": 25.00, "plants_in_stock": 6}


def test_exact_stock_order_allowed(client):
    fern = _plant(client, name="Fern", price=6.00, stock=3).get_json()
    assert _order(client, [{"plant_id": fern["id"],
                            "quantity": 3}]).status_code == 201
    assert _order(client, [{"plant_id": fern["id"],
                            "quantity": 1}]).status_code == 409
