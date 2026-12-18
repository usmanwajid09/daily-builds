# ski_resort_api

Flask API for a ski resort: lifts with open/closed status, lift passes with
multi-day discount pricing (adult $60/day for 1 day, $55 for 2-3 days, $50
for 4-7, $45 for 8-14; child 60% and senior 80% of the rate), and pass scans
validated against lift status and the pass validity window (closed lift,
out-of-window date or cancelled pass returns 409).

## Endpoints
- `POST /lifts` `{name, status?, difficulty?, capacity_per_hour?}` — 409 on duplicate name
- `GET /lifts?status=`, `GET /lifts/<id>`, `POST /lifts/<id>/status` `{status}`
- `POST /passes` `{holder, category?, days?, start_date}` — end_date computed from days
- `GET /passes`, `GET /passes/<id>`, `POST /passes/<id>/cancel`
- `POST /passes/<id>/scan` `{lift_id, date}` — 409 if lift closed / pass not valid that date
- `GET /revenue`

Run: `python ski_resort_api/demo.py` · Tests: `pytest tests/test_ski_resort_api.py -q`

Demo result: a 3-day adult pass costs $165 ($55/day) and a 1-day child pass
$36; a scan on the open gondola succeeds, while scanning a closed lift or
after expiry returns 409. Total revenue $201.
