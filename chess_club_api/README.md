# chess_club_api

Flask API for a chess club: members, match results (white/draw/black),
Elo rating updates (K=32, default rating 1200), win/draw/loss records
and a leaderboard. In-memory store.

## Endpoints
- `POST /members` — `{name, rating?}` → 201 (409 on duplicate name)
- `GET /members`, `GET /members/<id>`
- `POST /matches` — `{white_id, black_id, result}` → 201 with before/after ratings
- `GET /matches?member_id=` — list/filter
- `GET /leaderboard` — ranked by rating, then wins

Validation errors are JSON `{"error": ...}` with 400/404/409.

## Run
```
python chess_club_api/demo.py
pytest tests/test_chess_club_api.py
```
