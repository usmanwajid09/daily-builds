# print_shop_api

Flask API for a print shop: jobs are priced from pages × copies at
a per-page rate (black & white £0.10, colour £0.50), scaled by
paper size (A5 ×0.6, A4 ×1, A3 ×2), plus a per-copy binding fee
(staple £0.50, spiral £3.00). Jobs move
queued → printing → ready → collected; only a queued job can be
cancelled. In-memory store.

## Endpoints
- `POST /quote` — `{pages, copies, colour, paper_size, binding}` → price, no job created
- `POST /jobs` — same plus `customer` → 201, status `queued`
- `GET /jobs?status=`, `GET /jobs/<id>`
- `POST /jobs/<id>/advance` — next status (409 once collected/cancelled)
- `POST /jobs/<id>/cancel` — queued jobs only (409 otherwise)
- `GET /revenue` — collected revenue plus pipeline value

Validation errors are JSON `{"error": ...}` with 400/404/409.

## Run
```
python print_shop_api/demo.py
pytest tests/test_print_shop_api.py
```
