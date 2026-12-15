# arcade_api

Flask API for an arcade: game machines with token costs, players, token
purchases ($0.25/token), play sessions that deduct tokens (409 when the
balance is too low), per-machine high scores, a leaderboard, and revenue.

## Endpoints
- `POST /machines` `{name, genre?, token_cost?}` — 409 on duplicate name
- `GET /machines`, `GET /machines/<id>`
- `POST /players` `{name}`, `GET /players/<id>`
- `POST /token-purchases` `{player_id, tokens}`
- `POST /play-sessions` `{player_id, machine_id, score?}`
- `GET /leaderboard?machine_id=`, `GET /revenue`

Run: `python demo.py` · Tests: `pytest tests/test_arcade_api.py -q`
