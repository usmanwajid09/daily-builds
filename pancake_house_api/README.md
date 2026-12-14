# Pancake House API

A small Flask API for a pancake house: a menu of pancakes (priced per
pancake) and toppings, orders priced by stack size plus toppings, an
order status flow (placed → cooking → served), and daily revenue from
served orders. In-memory store; no database.

## Endpoints

| Method | Path | Description |
|---|---|---|
| GET | `/menu` | Full menu (pancakes + toppings) |
| POST | `/menu/pancakes` | Add a pancake `{name, price}` (201; duplicate name 409) |
| GET | `/menu/pancakes` | List pancakes |
| GET | `/menu/pancakes/<id>` | One pancake (404 if missing) |
| POST | `/menu/toppings` | Add a topping `{name, price}` (201; duplicate 409) |
| GET | `/menu/toppings` | List toppings |
| GET | `/menu/toppings/<id>` | One topping |
| POST | `/orders` | Place an order `{customer_name, pancake_id, stack_size=3, topping_ids=[]}`; total = stack × price + toppings |
| GET | `/orders?status=placed` | List orders, optionally filtered by status |
| GET | `/orders/<id>` | One order |
| POST | `/orders/<id>/advance` | placed → cooking → served (409 past served) |
| POST | `/orders/<id>/cancel` | Cancel a placed order (409 otherwise) |
| GET | `/revenue/daily?date=YYYY-MM-DD` | Served-order count and revenue for a day |

Errors are JSON: `{"error": "..."}` with 400 (validation), 404 (missing)
or 409 (conflict).

## Usage

```python
from pancake_house_api.pancake_house_api import create_app

client = create_app().test_client()
pancake = client.post("/menu/pancakes", json={"name": "Buttermilk", "price": 120}).get_json()
order = client.post("/orders", json={"customer_name": "Usman",
                                     "pancake_id": pancake["id"], "stack_size": 4}).get_json()
print(order["total"])  # 480
```

## Run

```bash
python pancake_house_api/demo.py
python -m pytest tests/test_pancake_house_api.py -q
```
