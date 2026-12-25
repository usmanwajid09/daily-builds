# terrarium_api

Flask API for a terrarium shop: stock and orders (409 on oversell),
plus moisture care — misting raises moisture (scaled by terrarium
size, capped at 100%) and `/needs-misting` lists dry terrariums.

- `POST /terrariums` `{name, size_litres, price, stock, humidity}`
- `GET /terrariums?max_price=5000`
- `POST /terrariums/<id>/mist` `{ml}`
- `GET /needs-misting?threshold=40`
- `POST /orders` `{terrarium_id, qty, customer}`, `GET /revenue`

Run `python demo.py`; tests in `tests/test_terrarium_api.py`.
