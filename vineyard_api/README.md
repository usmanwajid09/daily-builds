# vineyard_api

Flask API for a vineyard: wine batches (varietal, vintage, bottle stock,
price per bottle), tasting sessions with capacity (booking more spots than
remain returns 409), bottle sales with stock checks (overselling returns
409, cancelling a sale restocks), and revenue split between tastings and
bottle sales. Tastings default to $25 per person.

## Endpoints
- `POST /batches` `{name, varietal, vintage, bottles, price_per_bottle}` — 409 on duplicate name
- `GET /batches?varietal=`, `GET /batches/<id>`
- `POST /tastings` `{date, start_hour, capacity, price_per_person?}` — 409 on time clash
- `GET /tastings?date=`, `GET /tastings/<id>`, `POST /tastings/<id>/cancel` (cancels its bookings)
- `POST /bookings` `{tasting_id, guest, party_size}`, `GET /bookings`, `POST /bookings/<id>/cancel`
- `POST /sales` `{batch_id, customer, bottles}`, `GET /sales`, `POST /sales/<id>/cancel` (restocks)
- `GET /revenue`

Run: `python vineyard_api/demo.py` · Tests: `pytest tests/test_vineyard_api.py -q`

Demo result: a 12-spot tasting sells 10 spots ($250) and rejects a party of
5 with 409; 6 bottles of Reserve Red ($168) and 3 of Estate White ($66)
sell, leaving 114 bottles of red. Total revenue $484.
