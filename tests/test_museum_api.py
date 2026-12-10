"""Tests for museum_api, using Flask's test client."""
import pytest

from museum_api.app import create_app, remaining_capacity


@pytest.fixture
def client():
    app = create_app()
    app.config["TESTING"] = True
    return app.test_client()


def _exhibition(client, title="Ancient Egypt", **over):
    payload = {"title": title, "capacity": 10, "ticket_price": 12.0, **over}
    resp = client.post("/exhibitions", json=payload)
    assert resp.status_code == 201, resp.get_json()
    return resp.get_json()


def _buy(client, exhibition_id, **over):
    payload = {"buyer_name": "Usman", "quantity": 4, **over}
    return client.post(f"/exhibitions/{exhibition_id}/tickets", json=payload)


def test_create_exhibition(client):
    exhibition = _exhibition(client)
    assert exhibition["capacity"] == 10
    assert exhibition["tickets_sold"] == 0 and exhibition["remaining"] == 10
    assert client.get("/exhibitions/1").get_json() == exhibition
    assert len(client.get("/exhibitions").get_json()) == 1


def test_exhibition_validation_and_duplicate(client):
    for payload in ({}, {"title": "X"}, {"title": "X", "capacity": 0,
                                         "ticket_price": 5},
                    {"title": "X", "capacity": 5, "ticket_price": -1},
                    {"title": "X", "capacity": 2.5, "ticket_price": 5}):
        assert client.post("/exhibitions",
                           json=payload).status_code == 400, payload
    assert client.post("/exhibitions", json="nope").status_code == 400
    _exhibition(client)
    assert client.post("/exhibitions", json={
        "title": "ancient egypt", "capacity": 5,
        "ticket_price": 5}).status_code == 409
    assert client.get("/exhibitions/99").status_code == 404


def test_remaining_capacity_helper():
    assert remaining_capacity(10, 4) == 6
    assert remaining_capacity(10, 10) == 0


def test_buy_tickets(client):
    exhibition = _exhibition(client)
    resp = _buy(client, exhibition["id"])
    assert resp.status_code == 201
    ticket = resp.get_json()
    assert ticket["quantity"] == 4 and ticket["total_price"] == 48.0
    assert ticket["status"] == "confirmed"
    view = client.get(f"/exhibitions/{exhibition['id']}").get_json()
    assert view["tickets_sold"] == 4 and view["remaining"] == 6
    assert client.get(f"/tickets/{ticket['id']}").get_json() == ticket


def test_buy_default_quantity_one(client):
    exhibition = _exhibition(client)
    ticket = client.post(f"/exhibitions/{exhibition['id']}/tickets",
                         json={"buyer_name": "Usman"}).get_json()
    assert ticket["quantity"] == 1 and ticket["total_price"] == 12.0


def test_sold_out_conflict(client):
    exhibition = _exhibition(client, capacity=5)
    assert _buy(client, exhibition["id"], quantity=5).status_code == 201
    resp = _buy(client, exhibition["id"], buyer_name="Hamza", quantity=1)
    assert resp.status_code == 409
    assert "error" in resp.get_json()


def test_buy_more_than_remaining_conflict(client):
    exhibition = _exhibition(client)
    _buy(client, exhibition["id"], quantity=8)
    assert _buy(client, exhibition["id"], quantity=3).status_code == 409
    assert _buy(client, exhibition["id"], quantity=2).status_code == 201


def test_buy_validation(client):
    exhibition = _exhibition(client)
    for over in ({"buyer_name": ""}, {"quantity": 0}, {"quantity": -1},
                 {"quantity": 1.5}):
        assert _buy(client, exhibition["id"], **over).status_code == 400, over
    assert _buy(client, 99).status_code == 404
    assert client.get("/tickets/99").status_code == 404


def test_cancel_refunds_and_restores_capacity(client):
    exhibition = _exhibition(client, capacity=5)
    ticket = _buy(client, exhibition["id"], quantity=5).get_json()
    cancelled = client.post(f"/tickets/{ticket['id']}/cancel")
    assert cancelled.status_code == 200
    body = cancelled.get_json()
    assert body["status"] == "cancelled" and body["refund"] == 60.0
    view = client.get(f"/exhibitions/{exhibition['id']}").get_json()
    assert view["remaining"] == 5 and view["tickets_sold"] == 0
    assert _buy(client, exhibition["id"], quantity=5).status_code == 201


def test_double_cancel_conflict(client):
    exhibition = _exhibition(client)
    ticket = _buy(client, exhibition["id"]).get_json()
    client.post(f"/tickets/{ticket['id']}/cancel")
    assert client.post(f"/tickets/{ticket['id']}/cancel").status_code == 409
    assert client.post("/tickets/99/cancel").status_code == 404


def test_list_tickets_filters(client):
    first = _exhibition(client)
    second = _exhibition(client, "Space Age", capacity=20, ticket_price=9.0)
    _buy(client, first["id"])
    ticket = _buy(client, second["id"], buyer_name="Hamza",
                  quantity=2).get_json()
    client.post(f"/tickets/{ticket['id']}/cancel")
    assert len(client.get("/tickets").get_json()) == 2
    mine = client.get(f"/tickets?exhibition_id={first['id']}").get_json()
    assert [t["buyer_name"] for t in mine] == ["Usman"]
    cancelled = client.get("/tickets?status=cancelled").get_json()
    assert [t["buyer_name"] for t in cancelled] == ["Hamza"]
    assert client.get("/tickets?status=nope").status_code == 400
    assert client.get("/tickets?exhibition_id=x").status_code == 400


def test_summary_revenue_and_attendance(client):
    first = _exhibition(client)
    second = _exhibition(client, "Space Age", capacity=20, ticket_price=9.0)
    _buy(client, first["id"], quantity=4)          # 48.0
    ticket = _buy(client, second["id"], quantity=2).get_json()  # 18.0
    client.post(f"/tickets/{ticket['id']}/cancel")  # refunded, excluded
    summary = client.get("/summary").get_json()
    assert summary == {"exhibitions": 2, "capacity": 30, "attendance": 4,
                       "remaining": 26, "revenue": 48.0}
