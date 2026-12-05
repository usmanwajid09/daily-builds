# Sports League API

A tiny REST sports-league API built with Flask. Teams, fixtures,
results, a league table and a top-scorers chart live in an in-memory
store (fresh on every app start — nothing is written to disk), so it
is ideal for learning REST patterns and for testing with Flask's test
client.

## Why

A league table is a classic derived-data problem: the table is never
stored, it is computed from the recorded results every time it is
asked for. This app shows that shape — JSON in, JSON out, proper
status codes, validation at every step — without a database getting
in the way.

## Usage

```bash
pip install flask
python sports_league_api/demo.py
```

The demo creates four teams, plays four fixtures with scorers, and
prints the league table and top scorers. It uses Flask's test client,
so no server is started, and it runs from any directory.

To run the app for real:

```bash
flask --app "sports_league_api.app:create_app" run
```

## API

| Method | Route | Description |
| ------ | ----- | ----------- |
| POST | `/teams` | Create a team: `{"name": str}` |
| GET | `/teams` | List all teams |
| GET | `/teams/<id>` | Fetch one team |
| POST | `/fixtures` | Create a fixture: `{"home_team_id": int, "away_team_id": int, "date": "YYYY-MM-DD"?}` |
| GET | `/fixtures` | List all fixtures |
| GET | `/fixtures/<id>` | Fetch one fixture |
| POST | `/fixtures/<id>/result` | Record a result: `{"home_score": int, "away_score": int, "scorers": [...]?}` |
| GET | `/table` | League table, sorted by points, goal difference, goals for, then name |
| GET | `/top-scorers` | Players sorted by goals desc, then name asc |

A fixture starts `scheduled` and becomes `played` once its result is
recorded (exactly once — re-recording returns `409`). Points: win 3,
draw 1, loss 0. A table row looks like
`{"team": "Arsenal", "played": 2, "won": 1, "drawn": 1, "lost": 0,
"goals_for": 4, "goals_against": 2, "goal_difference": 2, "points": 4,
"form": "WD"}` — `form` is the last up to 5 results, most recent
last, `""` for a team with no matches. Scorers are optional in a
result payload: `{"player": "Saka", "team_id": 1, "goals": 2}`; a
scorer's team must be one of the fixture's teams and the scorers'
goals per team must not exceed that team's score.

Validation errors return `400` with `{"error": "..."}`; unknown ids
return `404`; a duplicate team name or a second result for a played
fixture returns `409`.

## Example output

```
League table:
  Arsenal: 4 pts, GD +2, GF 4, P 2 W1 D1 L0, form WD
  Liverpool: 4 pts, GD +2, GF 4, P 2 W1 D1 L0, form DW
  Spurs: 2 pts, GD +0, GF 3, P 2 W0 D2 L0, form DD
  Chelsea: 0 pts, GD -4, GF 1, P 2 W0 D0 L2, form LL

Leader: Arsenal with 4 points (GD +2, form WD)

Top scorers:
  Saka (Arsenal): 3 goals
  Salah (Liverpool): 3 goals
  Son (Spurs): 2 goals

Top scorer: Saka with 3 goals
```

(Arsenal leads Liverpool on the name tie-break: identical points,
goal difference and goals for.)

## Run tests

```bash
python -m pytest tests/test_sports_league_api.py -v
```

19 tests cover team/fixture CRUD, validation errors (`400`/`404`/
`409`), league-table maths (points and goal-difference ordering),
the form string (including the last-5 cap), duplicate team names,
re-recording a result, scorer validation, and top-scorers ordering.
