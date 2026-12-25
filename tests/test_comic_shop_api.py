"""Tests for comic_shop_api (inventory, pull lists, orders, errors)."""

import os
import sys

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))

import pytest

from comic_shop_api.comic_shop_api import create_app


@pytest.fixture()
def client():
    return create_app().test_client()


def add_comic(client, title="Starfall", issue=12, price=4.99, stock=10, **kw):
    resp = client.post("/comics", json={
        "title": title, "issue_number": issue, "price": price,
        "stock": stock, **kw})
    assert resp.status_code == 201, resp.get_json()
    return resp.get_json()


def test_create_get_and_list_comic(client):
    comic = add_comic(client, publisher="Nova Comics")
    assert comic["id"] == 1 and comic["series"] == "Starfall"
    assert comic["pull_list_customers"] == []
    assert client.get("/comics/1").get_json()["title"] == "Starfall"
    add_comic(client, title="Moon Bakery", issue=1, price=3.5, stock=0)
    assert len(client.get("/comics").get_json()["comics"]) == 2
    in_stock = client.get("/comics?in_stock=1").get_json()["comics"]
    assert [c["title"] for c in in_stock] == ["Starfall"]
    by_series = client.get("/comics?series=moon bakery").get_json()["comics"]
    assert len(by_series) == 1


def test_duplicate_issue_conflicts_but_new_issue_ok(client):
    add_comic(client)
    resp = client.post("/comics", json={
        "title": "starfall", "issue_number": 12, "price": 4.99})
    assert resp.status_code == 409
    assert add_comic(client, issue=13)["issue_number"] == 13


def test_comic_validation(client):
    bad_payloads = [
        {}, {"title": "  ", "issue_number": 1, "price": 1},
        {"title": "X", "issue_number": 0, "price": 1},
        {"title": "X", "issue_number": 1.5, "price": 1},
        {"title": "X", "issue_number": True, "price": 1},
        {"title": "X", "issue_number": 1, "price": 0},
        {"title": "X", "issue_number": 1, "price": -2},
        {"title": "X", "issue_number": 1, "price": "4.99"},
        {"title": "X", "issue_number": 1, "price": 1, "stock": -1},
        {"title": "X", "issue_number": 1, "price": 1, "stock": 2.5},
        {"title": "X", "issue_number": 1, "price": 1, "publisher": ""},
    ]
    for payload in bad_payloads:
        resp = client.post("/comics", json=payload)
        assert resp.status_code == 400, payload
        assert "error" in resp.get_json()
    assert client.post("/comics").status_code == 400  # no JSON body


def test_restock(client):
    comic = add_comic(client, stock=2)
    resp = client.post(f"/comics/{comic['id']}/restock", json={"quantity": 5})
    assert resp.status_code == 200 and resp.get_json()["stock"] == 7
    assert client.post("/comics/99/restock",
                       json={"quantity": 1}).status_code == 404
    for bad in (0, -1, 1.5, "3", None):
        assert client.post(f"/comics/{comic['id']}/restock",
                           json={"quantity": bad}).status_code == 400


def test_pull_list_create_and_duplicate(client):
    resp = client.post("/pull-lists",
                       json={"customer": "Usman", "series": "Starfall"})
    assert resp.status_code == 201
    entry = resp.get_json()
    assert entry["status"] == "active"
    dup = client.post("/pull-lists",
                      json={"customer": "usman", "series": "STARFALL"})
    assert dup.status_code == 409
    # Another customer / another series is fine.
    assert client.post("/pull-lists", json={
        "customer": "Ayesha", "series": "Starfall"}).status_code == 201
    assert client.post("/pull-lists", json={
        "customer": "Usman", "series": "Moon Bakery"}).status_code == 201
    assert len(client.get(
        "/pull-lists?customer=Usman").get_json()["pull_lists"]) == 2


def test_pull_list_validation_and_404(client):
    for payload in ({}, {"customer": "Usman"}, {"series": "Starfall"},
                    {"customer": " ", "series": "Starfall"}):
        assert client.post("/pull-lists", json=payload).status_code == 400
    assert client.get("/pull-lists/99").status_code == 404
    assert client.post("/pull-lists/99/cancel").status_code == 404


def test_new_issue_names_waiting_pull_list_customers(client):
    client.post("/pull-lists", json={"customer": "Usman", "series": "Starfall"})
    client.post("/pull-lists", json={"customer": "Ayesha", "series": "Starfall"})
    other = client.post("/pull-lists",
                        json={"customer": "Bilal", "series": "Starfall"})
    client.post(f"/pull-lists/{other.get_json()['id']}/cancel")
    comic = add_comic(client)
    assert comic["pull_list_customers"] == ["Usman", "Ayesha"]
    unrelated = add_comic(client, title="Moon Bakery", issue=1)
    assert unrelated["pull_list_customers"] == []


def test_pull_list_available_issues_and_cancel(client):
    add_comic(client, issue=12, stock=3)
    add_comic(client, issue=13, stock=0)
    entry = client.post("/pull-lists", json={
        "customer": "Usman", "series": "Starfall"}).get_json()
    detail = client.get(f"/pull-lists/{entry['id']}").get_json()
    assert [c["issue_number"] for c in detail["available_issues"]] == [12]
    cancelled = client.post(f"/pull-lists/{entry['id']}/cancel")
    assert cancelled.get_json()["status"] == "cancelled"
    assert client.post(
        f"/pull-lists/{entry['id']}/cancel").status_code == 409
    # Re-subscribing after cancelling is allowed.
    assert client.post("/pull-lists", json={
        "customer": "Usman", "series": "Starfall"}).status_code == 201
    active = client.get("/pull-lists?status=active").get_json()["pull_lists"]
    assert len(active) == 1


def test_order_success_decrements_stock_and_totals(client):
    a = add_comic(client, price=4.99, stock=10)
    b = add_comic(client, title="Moon Bakery", issue=1, price=3.50, stock=3)
    resp = client.post("/orders", json={
        "customer": "Usman",
        "items": [{"comic_id": a["id"], "quantity": 2},
                  {"comic_id": b["id"], "quantity": 1}]})
    assert resp.status_code == 201
    order = resp.get_json()
    assert order["total"] == pytest.approx(13.48)
    assert order["status"] == "confirmed"
    assert client.get(f"/comics/{a['id']}").get_json()["stock"] == 8
    assert client.get(f"/comics/{b['id']}").get_json()["stock"] == 2
    assert client.get(f"/orders/{order['id']}").get_json()["id"] == order["id"]
    assert len(client.get("/orders").get_json()["orders"]) == 1


def test_oversell_409_and_stock_untouched(client):
    a = add_comic(client, stock=5)
    b = add_comic(client, title="Moon Bakery", issue=1, stock=1)
    resp = client.post("/orders", json={
        "customer": "Greedy",
        "items": [{"comic_id": a["id"], "quantity": 3},
                  {"comic_id": b["id"], "quantity": 2}]})
    assert resp.status_code == 409
    assert "Moon Bakery" in resp.get_json()["error"]
    # The whole order is rejected: even the in-stock line did not move.
    assert client.get(f"/comics/{a['id']}").get_json()["stock"] == 5
    assert client.get("/orders").get_json()["orders"] == []


def test_duplicate_order_items_are_merged(client):
    a = add_comic(client, stock=5)
    resp = client.post("/orders", json={
        "customer": "Usman",
        "items": [{"comic_id": a["id"], "quantity": 3},
                  {"comic_id": a["id"], "quantity": 3}]})
    assert resp.status_code == 409  # 3 + 3 > 5 once merged
    resp = client.post("/orders", json={
        "customer": "Usman",
        "items": [{"comic_id": a["id"], "quantity": 2},
                  {"comic_id": a["id"], "quantity": 3}]})
    assert resp.status_code == 201
    assert resp.get_json()["items"][0]["quantity"] == 5
    assert client.get(f"/comics/{a['id']}").get_json()["stock"] == 0


def test_order_validation(client):
    a = add_comic(client)
    cases = [
        ({"items": [{"comic_id": a["id"], "quantity": 1}]}, 400),
        ({"customer": "Usman", "items": []}, 400),
        ({"customer": "Usman", "items": "x"}, 400),
        ({"customer": "Usman", "items": [{"quantity": 1}]}, 400),
        ({"customer": "Usman",
          "items": [{"comic_id": a["id"], "quantity": 0}]}, 400),
        ({"customer": "Usman",
          "items": [{"comic_id": a["id"], "quantity": 1.5}]}, 400),
        ({"customer": "Usman",
          "items": [{"comic_id": 99, "quantity": 1}]}, 404),
    ]
    for payload, expected in cases:
        resp = client.post("/orders", json=payload)
        assert resp.status_code == expected, payload


def test_cancel_order_restocks_once(client):
    a = add_comic(client, stock=4)
    order = client.post("/orders", json={
        "customer": "Usman",
        "items": [{"comic_id": a["id"], "quantity": 3}]}).get_json()
    assert client.get(f"/comics/{a['id']}").get_json()["stock"] == 1
    cancelled = client.post(f"/orders/{order['id']}/cancel")
    assert cancelled.get_json()["status"] == "cancelled"
    assert client.get(f"/comics/{a['id']}").get_json()["stock"] == 4
    assert client.post(f"/orders/{order['id']}/cancel").status_code == 409
    assert client.post("/orders/99/cancel").status_code == 404


def test_summary_revenue_and_counts(client):
    a = add_comic(client, price=5.0, stock=10)
    b = add_comic(client, title="Moon Bakery", issue=1, price=2.0, stock=4)
    client.post("/pull-lists", json={"customer": "Usman", "series": "Starfall"})
    client.post("/orders", json={
        "customer": "Usman",
        "items": [{"comic_id": a["id"], "quantity": 2},
                  {"comic_id": b["id"], "quantity": 1}]})
    doomed = client.post("/orders", json={
        "customer": "Ayesha",
        "items": [{"comic_id": a["id"], "quantity": 1}]}).get_json()
    client.post(f"/orders/{doomed['id']}/cancel")
    summary = client.get("/summary").get_json()
    assert summary["revenue"] == pytest.approx(12.0)  # cancelled excluded
    assert summary["orders"] == 1 and summary["cancelled_orders"] == 1
    assert summary["copies_sold"] == 3
    assert summary["copies_in_stock"] == 11
    assert summary["stock_value"] == pytest.approx(8 * 5.0 + 3 * 2.0)
    assert summary["active_pull_lists"] == 1 and summary["comics"] == 2


def test_unknown_ids_and_routes_are_json_404(client):
    for resp in (client.get("/comics/99"), client.get("/orders/99"),
                 client.get("/pull-lists/99"), client.get("/nope")):
        assert resp.status_code == 404
        assert resp.get_json() == {"error": "not found"} or \
            "error" in resp.get_json()


def test_apps_are_isolated(client):
    add_comic(client)
    fresh = create_app().test_client()
    assert fresh.get("/comics").get_json()["comics"] == []
    assert fresh.get("/summary").get_json()["revenue"] == 0
