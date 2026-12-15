# mini_golf_api

Flask API for mini golf: courses defined by per-hole pars, player rounds,
per-hole score entry (duplicate hole = 409) with birdie/par/bogey labelling,
running total and vs-par, and a leaderboard of completed rounds.

## Endpoints
- `POST /courses` `{name, pars: [2..5, ...]}` — 409 on duplicate name
- `GET /courses`, `GET /courses/<id>`
- `POST /rounds` `{course_id, player}`, `GET /rounds/<id>`
- `POST /rounds/<id>/scores` `{hole, strokes}`
- `GET /leaderboard?course_id=`

Run: `python demo.py` · Tests: `pytest tests/test_mini_golf_api.py -q`
