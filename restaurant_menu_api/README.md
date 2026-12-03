# restaurant_menu_api

A small Flask REST API for a restaurant menu: full CRUD on dishes, with
filters by category and vegetarian flag, and a specials list giving the
cheapest dish in each category.

All data lives in memory — nothing is written to disk — and every
response is JSON.

## Endpoints

| Method | Path | Description |
| ------ | ---- | ----------- |
| POST | `/dishes` | Add a dish: `{"name", "category", "price", "vegetarian"}` |
| GET | `/menu` | List dishes; optional `?category=` and `?vegetarian=true\|false` filters |
| GET | `/menu/<id>` | One dish |
| PUT | `/dishes/<id>` | Update a dish (any subset of fields) |
| DELETE | `/dishes/<id>` | Remove a dish |
| GET | `/menu/specials` | Cheapest dish per category |

Errors: `400` for a price not greater than 0 (or a bad vegetarian
filter); `404` for an unknown dish id.

## How to run

```bash
python restaurant_menu_api/demo.py
```

Or start the API yourself:

```python
from restaurant_menu_api.app import create_app
app = create_app()
app.run(port=5000)
```

Run the tests with:

```bash
python -m pytest tests/test_restaurant_menu_api.py -q
```

## Example output

```
Menu has 5 dishes:
  - Margherita Pizza (mains, veg): 850
  - Chicken Karahi (mains, non-veg): 1200
  - Daal Fry (mains, veg): 450
  - Gulab Jamun (desserts, veg): 300
  - Kulfi (desserts, veg): 250

Vegetarian dishes: 4
Mains: 3

Cheapest dish per category:
  - mains: Daal Fry at 450
  - desserts: Kulfi at 250

Updated Margherita Pizza price to 900
Deleted dish 5: Kulfi
Menu now has 4 dishes

Zero price -> 400: price is required and must be greater than 0
Unknown dish -> 404: No dish with id 99
```
