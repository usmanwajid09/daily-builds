# laser_tag_api

Flask API for laser tag: arenas with capacity, games (overlapping arena
slots return 409), red/blue players (joining past capacity or twice
returns 409), per-player scoring, team totals with a winner on the
scoreboard, finish/cancel, and revenue at $12 per player.

## Endpoints
- `POST /arenas` `{name, capacity}` — 409 on duplicate name
- `GET /arenas`, `GET /arenas/<id>`
- `POST /games` `{arena_id, date, start_hour, hours?}` — 409 on slot clash
- `GET /games?date=`, `GET /games/<id>`
- `POST /games/<id>/players` `{name, team: red|blue}` — 409 at capacity / duplicate
- `POST /games/<id>/players/<player_id>/score` `{points}`
- `GET /games/<id>/scoreboard`, `POST /games/<id>/finish`, `POST /games/<id>/cancel`
- `GET /revenue`

Run: `python demo.py` · Tests: `pytest tests/test_laser_tag_api.py -q`
