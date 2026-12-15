# climbing_gym_api

Flask API for a bouldering gym: routes with V-grades (V0–V12), climber
check-in/out (double check-in = 409), send logging (must be checked in,
duplicate send = 409, first-attempt sends flagged as flashes), per-climber
summary with hardest send and grade pyramid, and a leaderboard.

## Endpoints
- `POST /routes` `{name, grade, wall?}`, `GET /routes?grade=`, `GET /routes/<id>`
- `POST /climbers` `{name}`, `POST /climbers/<id>/checkin|checkout`
- `POST /sends` `{climber_id, route_id, attempts?}`
- `GET /climbers/<id>/summary`, `GET /leaderboard`

Run: `python demo.py` · Tests: `pytest tests/test_climbing_gym_api.py -q`
