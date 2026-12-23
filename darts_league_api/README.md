# darts_league_api

Darts league API (Flask, in-memory). Players register once, match
results record legs won, 180s and each player's best checkout of the
match, and the standings are computed from the results: 2 points per
win, ties broken by leg difference, legs won, then 180s.

## Endpoints

| Method | Path | Notes |
|---|---|---|
| POST | `/players` | name (unique), optional nickname |
| GET | `/players`, `/players/<id>` | includes computed stats |
| POST | `/matches` | player_a, player_b (ids), date, legs_a, legs_b (0-10, must differ), optional one_eighties_a/b (0-20), checkout_a/b (2-170) |
| GET | `/matches` | filter by `player_id`, `date` |
| GET | `/matches/<id>` | includes winner id |
| GET | `/standings`, `/leaderboard` | ranked table with position |
| GET | `/summary` | players, matches, legs, 180s, current leader |

The same pair cannot play each other twice on one date (either order).

Invalid input returns 400, unknown player/match ids 404, and
duplicate players or duplicate same-day fixtures 409.

## Demo

```bash
python darts_league_api/demo.py
```

## Limitations

In-memory only (state resets on restart); no draws, sets, averages,
venues/boards or entry-fee revenue.

## Tests

```bash
python -m pytest tests/test_darts_league_api.py -q
```
