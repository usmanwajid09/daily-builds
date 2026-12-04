"""Tests for the auction_api Flask app, using Flask's test client."""
import pytest

from auction_api.app import create_app

FUTURE = "2030-06-01T12:00:00Z"
PAST = "2020-06-01T12:00:00Z"


@pytest.fixture
def client():
    app = create_app()
    app.config["TESTING"] = True
    return app.test_client()


def _auction(client, title="Vintage camera", **extra):
    payload = {
        "title": title,
        "starting_bid": 100,
        "min_increment": 10,
        "end_time": FUTURE,
    }
    payload.update(extra)
    return client.post("/auctions", json=payload)


def _bid(client, auction_id, bidder="ali", amount=110):
    return client.post(
        f"/auctions/{auction_id}/bids", json={"bidder": bidder, "amount": amount}
    )


def test_list_starts_empty(client):
    assert client.get("/auctions").get_json() == []


def test_create_auction_returns_201(client):
    resp = _auction(client, "Vintage camera", description="35mm rangefinder")
    assert resp.status_code == 201
    assert resp.get_json() == {
        "id": 1,
        "title": "Vintage camera",
        "description": "35mm rangefinder",
        "starting_bid": 100,
        "min_increment": 10,
        "end_time": "2030-06-01T12:00:00+00:00",
        "status": "open",
        "current_bid": 100,
        "winner": None,
        "winning_bid": None,
    }


def test_create_defaults(client):
    auction = client.post(
        "/auctions",
        json={"title": "Bare", "starting_bid": 50, "end_time": FUTURE},
    ).get_json()
    assert auction["min_increment"] == 1
    assert auction["description"] == ""
    assert auction["status"] == "open"
    assert auction["current_bid"] == 50


def test_create_validation_errors(client):
    assert _auction(client, "").status_code == 400
    assert _auction(client, "   ").status_code == 400
    assert _auction(client, 42).status_code == 400
    assert _auction(client, "T", description=7).status_code == 400
    assert _auction(client, "T", starting_bid=0).status_code == 400
    assert _auction(client, "T", starting_bid=-5).status_code == 400
    assert _auction(client, "T", starting_bid="100").status_code == 400
    assert _auction(client, "T", starting_bid=True).status_code == 400
    assert _auction(client, "T", starting_bid=None).status_code == 400
    assert _auction(client, "T", min_increment=0).status_code == 400
    assert _auction(client, "T", min_increment=-1).status_code == 400
    assert _auction(client, "T", min_increment="5").status_code == 400
    assert _auction(client, "T", end_time=PAST).status_code == 400
    assert _auction(client, "T", end_time="not a date").status_code == 400
    assert _auction(client, "T", end_time=12345).status_code == 400
    assert _auction(client, "T", end_time=None).status_code == 400


def test_create_missing_fields(client):
    assert client.post("/auctions", json={"title": "No bid"}).status_code == 400
    assert client.post(
        "/auctions", json={"starting_bid": 10, "end_time": FUTURE}
    ).status_code == 400
    assert client.post(
        "/auctions", json={"title": "No end", "starting_bid": 10}
    ).status_code == 400
    assert client.post("/auctions", json={}).status_code == 400
    assert client.post("/auctions").status_code == 400


def test_get_auction_and_404(client):
    aid = _auction(client, "Hello").get_json()["id"]
    assert client.get(f"/auctions/{aid}").get_json()["title"] == "Hello"
    assert client.get("/auctions/999").status_code == 404
    assert client.get("/auctions/999").get_json() == {
        "error": "auction 999 not found"
    }


def test_place_bid_happy_path(client):
    aid = _auction(client).get_json()["id"]
    resp = _bid(client, aid, "ali", 110)
    assert resp.status_code == 201
    assert resp.get_json() == {"bidder": "ali", "amount": 110}
    auction = client.get(f"/auctions/{aid}").get_json()
    assert auction["current_bid"] == 110
    # Exactly current_bid + min_increment is accepted.
    assert _bid(client, aid, "usman", 120).status_code == 201
    assert client.get(f"/auctions/{aid}").get_json()["current_bid"] == 120


def test_bid_below_minimum_rejected(client):
    aid = _auction(client).get_json()["id"]
    assert _bid(client, aid, "ali", 109).status_code == 400
    assert _bid(client, aid, "ali", 100).status_code == 400
    assert _bid(client, aid, "ali", 50).status_code == 400
    assert client.get(f"/auctions/{aid}").get_json()["current_bid"] == 100
    _bid(client, aid, "ali", 110)
    assert _bid(client, aid, "usman", 119).status_code == 400
    assert _bid(client, aid, "usman", 120).status_code == 201


def test_bid_validation_errors(client):
    aid = _auction(client).get_json()["id"]
    assert _bid(client, aid, "", 110).status_code == 400
    assert _bid(client, aid, "   ", 110).status_code == 400
    assert _bid(client, aid, 42, 110).status_code == 400
    assert _bid(client, aid, "ali", "110").status_code == 400
    assert _bid(client, aid, "ali", None).status_code == 400
    assert _bid(client, aid, "ali", True).status_code == 400
    assert client.post(f"/auctions/{aid}/bids", json={}).status_code == 400
    assert client.post(f"/auctions/{aid}/bids").status_code == 400


def test_bid_unknown_auction_404(client):
    assert _bid(client, 999, "ali", 110).status_code == 404
    assert client.get("/auctions/999/bids").status_code == 404
    assert client.post("/auctions/999/close").status_code == 404


def test_list_bids_in_placement_order(client):
    aid = _auction(client).get_json()["id"]
    assert client.get(f"/auctions/{aid}/bids").get_json() == []
    _bid(client, aid, "ali", 110)
    _bid(client, aid, "usman", 150)
    _bid(client, aid, "ali", 175)
    assert client.get(f"/auctions/{aid}/bids").get_json() == [
        {"bidder": "ali", "amount": 110},
        {"bidder": "usman", "amount": 150},
        {"bidder": "ali", "amount": 175},
    ]


def test_close_with_bids_declares_winner(client):
    aid = _auction(client).get_json()["id"]
    _bid(client, aid, "ali", 110)
    _bid(client, aid, "usman", 150)
    resp = client.post(f"/auctions/{aid}/close")
    assert resp.status_code == 200
    closed = resp.get_json()
    assert closed["status"] == "closed"
    assert closed["winner"] == "usman"
    assert closed["winning_bid"] == 150
    assert closed["current_bid"] == 150


def test_close_without_bids(client):
    aid = _auction(client).get_json()["id"]
    closed = client.post(f"/auctions/{aid}/close").get_json()
    assert closed["status"] == "closed"
    assert closed["winner"] is None
    assert closed["winning_bid"] == 100


def test_close_twice_is_409(client):
    aid = _auction(client).get_json()["id"]
    assert client.post(f"/auctions/{aid}/close").status_code == 200
    resp = client.post(f"/auctions/{aid}/close")
    assert resp.status_code == 409
    assert "already closed" in resp.get_json()["error"]


def test_bid_after_close_is_409(client):
    aid = _auction(client).get_json()["id"]
    _bid(client, aid, "ali", 110)
    client.post(f"/auctions/{aid}/close")
    resp = _bid(client, aid, "usman", 200)
    assert resp.status_code == 409
    assert "closed" in resp.get_json()["error"]


def test_full_workflow(client):
    aid = _auction(client, "Painting", starting_bid=50, min_increment=5).get_json()["id"]
    assert _bid(client, aid, "ali", 55).status_code == 201
    assert _bid(client, aid, "usman", 59).status_code == 400
    assert _bid(client, aid, "usman", 60).status_code == 201
    closed = client.post(f"/auctions/{aid}/close").get_json()
    assert closed["winner"] == "usman"
    assert closed["winning_bid"] == 60


def test_status_filter(client):
    _auction(client, "A")
    aid_b = _auction(client, "B").get_json()["id"]
    client.post(f"/auctions/{aid_b}/close")
    assert [a["title"] for a in client.get(
        "/auctions", query_string={"status": "closed"}).get_json()] == ["B"]
    assert [a["title"] for a in client.get(
        "/auctions", query_string={"status": "open"}).get_json()] == ["A"]
    assert client.get("/auctions", query_string={"status": "nope"}).status_code == 400


def test_fresh_store_per_app():
    first = create_app().test_client()
    _auction(first, "Only here")
    assert len(first.get("/auctions").get_json()) == 1
    second = create_app().test_client()
    assert second.get("/auctions").get_json() == []


def test_unknown_route_is_404(client):
    assert client.get("/nope").status_code == 404
