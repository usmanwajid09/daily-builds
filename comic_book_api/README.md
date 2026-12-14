# Comic Book API

A small Flask API for a comic shop: a catalogue of issues, customers with
pull-list subscriptions per series, new-issue arrivals that automatically
pull one copy for every subscriber, and pickup tracking. In-memory store;
no database.

## Endpoints

| Method | Path | Description |
|---|---|---|
| POST | `/comics` | Catalogue an issue `{series, issue_number, price, shelf_stock=0}` (201; duplicate issue 409) |
| GET | `/comics?series=spider` | List/search issues |
| GET | `/comics/<id>` | One issue |
| POST | `/comics/<id>/sell` | Walk-in sale `{quantity=1}` from shelf stock (oversell 409) |
| POST | `/customers` | Add a customer `{name, email?}` (201; duplicate name 409) |
| GET | `/customers` / `/customers/<id>` | List / one customer |
| POST | `/subscriptions` | Subscribe `{customer_id, series}` to a pull list (duplicate 409) |
| GET | `/customers/<id>/pull-list` | Subscriptions + copies awaiting pickup |
| DELETE | `/subscriptions/<id>` | Cancel a subscription |
| POST | `/arrivals` | New issue `{series, issue_number, price, copies}`; pulls a copy per subscriber, rest to shelf (fewer copies than subscribers 409) |
| GET | `/pull-copies?status=awaiting_pickup&customer_id=1` | List pull copies |
| POST | `/pull-copies/<id>/pickup` | Mark a pull copy picked up (repeat 409) |

Errors are JSON: `{"error": "..."}` with 400 (validation), 404 (missing)
or 409 (conflict).

## Usage

```python
from comic_book_api.comic_book_api import create_app

client = create_app().test_client()
customer = client.post("/customers", json={"name": "Usman"}).get_json()
client.post("/subscriptions", json={"customer_id": customer["id"], "series": "Batman"})
arrival = client.post("/arrivals", json={"series": "Batman", "issue_number": 7,
                                         "price": 850, "copies": 3}).get_json()
print(len(arrival["pull_copies"]))  # 1
```

## Run

```bash
python comic_book_api/demo.py
python -m pytest tests/test_comic_book_api.py -q
```
