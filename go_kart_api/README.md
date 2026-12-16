# go_kart_api

Flask API for a go-kart track: karts (with maintenance status), race
sessions ($25/hour, overlapping slots for the same kart return 409),
lap-time recording, a fastest-lap leaderboard (best lap per driver),
cancellations, and a revenue summary.

## Endpoints
- `POST /karts` `{number, kart_type?}` — 409 on duplicate number
- `GET /karts?status=`, `GET /karts/<id>`
- `POST /karts/<id>/status` `{status: available|maintenance}`
- `POST /sessions` `{kart_id, driver, date, start_hour, hours?}` — 409 on slot clash / maintenance
- `GET /sessions?date=`, `GET /sessions/<id>`, `POST /sessions/<id>/cancel`
- `POST /sessions/<id>/laps` `{lap_time_seconds}`, `GET /sessions/<id>/laps`
- `GET /leaderboard`, `GET /revenue`

Run: `python demo.py` · Tests: `pytest tests/test_go_kart_api.py -q`
