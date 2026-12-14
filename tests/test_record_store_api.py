"""Tests for the record_store_api Flask app, using Flask's test client."""
import pytest

from record_store_api.record_store_api import create_app


@pytest.fixture
def client():
    app = create_app()
    app.config["TESTING"] = True
    return app.test_client()


def _record(client, artist="Miles Davis", title="Kind of Blue",
            genre="Jazz", price=4500, stock=5):
    resp = client.post("/records", json={"artist": artist, "title": title,
                                         "genre": genre, "price": price,
                                         "stock": stock})
    assert resp.status_code == 201, resp.get_json()
    return resp.get_json()


def test_create_and_fetch_record(client):
    record = _record(client)
    assert record["stock"] == 5
    assert client.get(f"/records/{record['id']}").get_json() == record
    assert len(client.get("/records").get_json()) == 1


def test_create_validation(client):
    base = {"artist": "A", "title": "T", "genre": "Jazz", "price": 100}
    for payload in ({**base, "artist": " "}, {**base, "title": ""},
                    {**base, "genre": None}, {**base, "price": 0},
                    {**base, "price": "100"}, {**base, "stock": -1},
                    {**base, "stock": 1.5}, {"artist": "A"}):
        assert client.post("/records", json=payload).status_code == 400, payload
    assert client.post("/records", json="nope").status_code == 400


def test_duplicate_artist_title_conflict(client):
    _record(client)
    resp = client.post("/records", json={"artist": "miles davis",
                                         "title": "KIND OF BLUE",
                                         "genre": "Jazz", "price": 1})
    assert resp.status_code == 409
    # Same artist, different title is fine.
    _record(client, title="Bitches Brew")


def test_missing_record_404(client):
    assert client.get("/records/99").status_code == 404
    assert client.post("/records/99/sell", json={"quantity": 1}).status_code == 404
    assert client.post("/records/99/restock", json={"quantity": 1}).status_code == 404


def test_search_by_genre_and_artist(client):
    _record(client)
    _record(client, "John Coltrane", "A Love Supreme")
    _record(client, "Nusrat Fateh Ali Khan", "Mustt Mustt", "Qawwali")
    assert len(client.get("/records?genre=jazz").get_json()) == 2
    assert len(client.get("/records?genre=Qawwali").get_json()) == 1
    assert len(client.get("/records?artist=coltrane").get_json()) == 1
    assert client.get("/records?genre=Metal").get_json() == []


def test_in_stock_filter_and_bad_value(client):
    _record(client, stock=0)
    _record(client, title="Bitches Brew", stock=3)
    assert len(client.get("/records?in_stock=true").get_json()) == 1
    assert len(client.get("/records?in_stock=false").get_json()) == 1
    assert client.get("/records?in_stock=maybe").status_code == 400


def test_genres_counts(client):
    _record(client)
    _record(client, "John Coltrane", "A Love Supreme")
    _record(client, "Nusrat Fateh Ali Khan", "Mustt Mustt", "Qawwali")
    genres = {g["genre"]: g["titles"] for g in client.get("/genres").get_json()}
    assert genres == {"Jazz": 2, "Qawwali": 1}


def test_sell_decrements_stock_and_logs_sale(client):
    record = _record(client, price=100, stock=5)
    resp = client.post(f"/records/{record['id']}/sell", json={"quantity": 2})
    body = resp.get_json()
    assert body["stock_remaining"] == 3
    assert body["sale"]["total"] == 200
    assert client.get(f"/records/{record['id']}").get_json()["stock"] == 3
    assert len(client.get("/sales").get_json()) == 1


def test_sell_default_quantity_one(client):
    record = _record(client, stock=5)
    body = client.post(f"/records/{record['id']}/sell").get_json()
    assert body["sale"]["quantity"] == 1
    assert body["stock_remaining"] == 4


def test_oversell_conflict(client):
    record = _record(client, stock=2)
    assert client.post(f"/records/{record['id']}/sell",
                       json={"quantity": 3}).status_code == 409
    client.post(f"/records/{record['id']}/sell", json={"quantity": 2})
    assert client.post(f"/records/{record['id']}/sell",
                       json={"quantity": 1}).status_code == 409
    assert client.get(f"/records/{record['id']}").get_json()["stock"] == 0


def test_sell_and_restock_validation(client):
    record = _record(client)
    for quantity in (0, -1, 1.5, "2", True):
        assert client.post(f"/records/{record['id']}/sell",
                           json={"quantity": quantity}).status_code == 400
        assert client.post(f"/records/{record['id']}/restock",
                           json={"quantity": quantity}).status_code == 400


def test_restock(client):
    record = _record(client, stock=1)
    body = client.post(f"/records/{record['id']}/restock",
                       json={"quantity": 4}).get_json()
    assert body["stock"] == 5


def test_update_price(client):
    record = _record(client, price=100)
    body = client.put(f"/records/{record['id']}/price",
                      json={"price": 150}).get_json()
    assert body["price"] == 150
    assert client.put(f"/records/{record['id']}/price",
                      json={"price": 0}).status_code == 400
    assert client.put("/records/99/price", json={"price": 1}).status_code == 404


def test_low_stock_and_sales_summary(client):
    first = _record(client, price=100, stock=2)
    _record(client, title="Bitches Brew", price=200, stock=10)
    assert [r["id"] for r in client.get("/records/low-stock?threshold=2").get_json()] == [first["id"]]
    assert client.get("/records/low-stock?threshold=x").status_code == 400
    client.post(f"/records/{first['id']}/sell", json={"quantity": 2})
    summary = client.get("/sales/summary").get_json()
    assert summary == {"sales": 1, "units_sold": 2, "revenue": 200}
