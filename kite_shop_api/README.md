# kite_shop_api

Flask API for a kite shop: kites rated by flyable wind range, stock
tracking, orders that decrement stock (409 on oversell), and revenue.

- `POST /kites` `{name, wind_min, wind_max, price, stock}`
- `GET /kites?wind=18` in-stock kites flyable at that wind speed
- `POST /orders` `{kite_id, qty, customer}`
- `GET /orders`, `GET /revenue`

Run `python demo.py`; tests in `tests/test_kite_shop_api.py`.
