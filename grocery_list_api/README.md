# Grocery List API

A small in-memory Flask REST API for shopping lists: categorised items,
check-off, and cost totals.

## Endpoints

| Method | Route | Description |
| ------ | ----- | ----------- |
| POST | `/lists` | Create a list (`name`) |
| GET | `/lists` | List all lists |
| GET | `/lists/<id>` | Get a list with items and totals |
| DELETE | `/lists/<id>` | Delete a list |
| POST | `/lists/<id>/items` | Add an item (`name`, `quantity`, `category`, `price`) |
| PATCH | `/lists/<id>/items/<item_id>` | Update `checked`, `quantity`, or `price` |
| DELETE | `/lists/<id>/items/<item_id>` | Remove an item |
| GET | `/lists/<id>/summary` | Totals: item counts, checked cost, per-category counts |

Categories: `produce`, `dairy`, `bakery`, `meat`, `pantry`, `frozen`,
`household`, `other`. Bad input returns `400` with a clear message;
unknown ids return `404`.

## Run the demo

```bash
python grocery_list_api/demo.py
```

## Example output

```
Created list #1: Weekly Shop
Added #1: 2 x Milk (dairy) @ Rs 320 each
Added #2: 1 x Bread (bakery) @ Rs 180 each
Added #3: 6 x Apples (produce) @ Rs 90 each
Added #4: 1 x Rice 5kg (pantry) @ Rs 1450 each
Checked off: Milk, Bread
Totals: 4 items, 2 checked, 2 unchecked
Estimated cost: Rs 2810, checked so far: Rs 820
  bakery: 1/1 checked
  dairy: 1/1 checked
  pantry: 0/1 checked
  produce: 0/1 checked
```

## Tests

```bash
python -m pytest tests/test_grocery_list_api.py -q
```

8 tests: list/item creation, totals and category breakdown, check-off,
validation (bad category, quantity, price, non-boolean `checked`), 404s,
item/list deletion.
