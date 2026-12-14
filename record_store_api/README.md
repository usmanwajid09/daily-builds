# Record Store API

A small Flask API for a vinyl record shop: inventory with artist, title,
genre, price and stock; search by genre or artist; selling that
decrements stock and refuses to oversell; restocking; and a sales log
with a revenue summary. In-memory store; no database.

## Endpoints

| Method | Path | Description |
|---|---|---|
| POST | `/records` | Add a record `{artist, title, genre, price, stock=0}` (201; same artist+title 409) |
| GET | `/records?genre=jazz&artist=miles&in_stock=true` | List/search records |
| GET | `/records/<id>` | One record (404 if missing) |
| GET | `/genres` | Genre list with title counts |
| POST | `/records/<id>/sell` | Sell `{quantity=1}`; decrements stock, oversell 409 |
| POST | `/records/<id>/restock` | Restock `{quantity}` |
| PUT | `/records/<id>/price` | Change price `{price}` |
| GET | `/records/low-stock?threshold=2` | Records at or below the threshold |
| GET | `/sales` | Sale log |
| GET | `/sales/summary` | Sales count, units sold, revenue |

Errors are JSON: `{"error": "..."}` with 400 (validation), 404 (missing)
or 409 (conflict / oversell).

## Usage

```python
from record_store_api.record_store_api import create_app

client = create_app().test_client()
record = client.post("/records", json={"artist": "Miles Davis",
                                       "title": "Kind of Blue", "genre": "Jazz",
                                       "price": 4500, "stock": 5}).get_json()
print(client.post(f"/records/{record['id']}/sell",
                  json={"quantity": 2}).get_json()["stock_remaining"])  # 3
```

## Run

```bash
python record_store_api/demo.py
python -m pytest tests/test_record_store_api.py -q
```
