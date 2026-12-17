# aquarium_api

Flask API for an aquarium: tanks/exhibits with fish capacity (overfilling
returns 409), timed-entry slots (overlaps return 409) with spots-left
tracking, ticket sales by category (adult $20, child $10, senior $15;
overselling a slot returns 409), cancellations that free spots, and a
revenue breakdown by category.

## Endpoints
- `POST /tanks` `{name, exhibit?, species?, volume_litres, capacity_fish, fish_count?}` — 409 on duplicate name / over capacity
- `GET /tanks?exhibit=`, `GET /tanks/<id>`
- `POST /tanks/<id>/add-fish` `{count}`, `POST /tanks/<id>/remove-fish` `{count}`
- `POST /slots` `{date, start_hour, hours?, capacity}` — 409 on overlap
- `GET /slots?date=`, `GET /slots/<id>`, `POST /slots/<id>/cancel` (cancels its tickets)
- `POST /tickets` `{slot_id, visitor, category?, quantity}`
- `GET /tickets?slot_id=`, `GET /tickets/<id>`, `POST /tickets/<id>/cancel`
- `GET /revenue`

Run: `python -m aquarium_api.demo` · Tests: `pytest tests/test_aquarium_api.py -q`

Demo result: 2 tanks created, 3 sharks added (15/40), a 10:00–12:00 slot
(capacity 100) sells 2 adult + 3 child tickets ($70 revenue, 95 spots
left), and a 200-ticket order is rejected with 409.
