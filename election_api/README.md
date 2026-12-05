# Election API

A small REST election API built with Flask, with ranked-choice
(instant-runoff) tallying. Elections, candidates, and ballots live in
an in-memory store (fresh on every app start — nothing is written to
disk), so it is ideal for learning REST patterns and for testing with
Flask's test client.

## Why

Ranked-choice voting is a good fit for a small API: creating elections,
adding candidates, and casting ranked ballots are simple CRUD, while
the tally is a genuinely interesting algorithm — rounds of counting,
eliminating the lowest candidate, and redistributing ballots until
someone holds a majority.

## Usage

```bash
pip install flask
python election_api/demo.py
```

The demo runs two elections through the test client (no server is
started): a 9-ballot Club President race decided in 2 rounds after an
elimination, and a 5-ballot Snack Vote decided in round 1 by majority.
It prints every round's counts and the winner.

To run the app for real:

```bash
flask --app "election_api.app:create_app" run
```

## API

| Method | Route | Description |
| ------ | ----- | ----------- |
| POST | `/elections` | Create an election: `{"title": str, "description": str?}` |
| GET | `/elections` | List all elections |
| GET | `/elections/<id>` | Fetch one election |
| POST | `/elections/<id>/candidates` | Add a candidate: `{"name": str}` |
| GET | `/elections/<id>/candidates` | List an election's candidates |
| POST | `/elections/<id>/votes` | Cast a ranked ballot: `{"voter_id": str, "ranking": [candidate_id, ...]}` |
| GET | `/elections/<id>/results` | Ranked-choice tally: rounds, eliminations, winner |

Validation errors return `400` with `{"error": "..."}`; unknown ids
return `404`; a voter voting twice in the same election returns `409`.
A ballot's `ranking` must be a non-empty list of that election's
candidate ids with no duplicates. An election looks like
`{"id": 1, "title": "Club President", "description": "", "candidates":
[...], "total_ballots": 0}`.

## Ranked-choice tally

Each round counts every ballot's highest-ranked candidate who is still
standing. A candidate with more than 50% of the valid ballots wins
immediately. Otherwise the candidate with the fewest votes is
eliminated — ties are broken deterministically by eliminating the
lowest candidate id first — and the next round redistributes those
ballots to their next preference. If only one candidate remains, that
candidate wins. Ballots whose ranked candidates are all eliminated are
exhausted and count for nobody in later rounds.

`GET /elections/<id>/results` returns
`{"election_id": 1, "total_ballots": 9, "rounds": [{"round": 1,
"counts": [{"candidate_id": 1, "name": "Ayesha", "votes": 4}, ...],
"eliminated": {"candidate_id": 3, "name": "Chen", "votes": 2}}, ...],
"winner": {"id": 1, "name": "Ayesha"}}`.

## Example output

```
Election 1 (Club President): 9 ballots
  Round 1: Ayesha=4, Bilal=3, Chen=2, eliminated Chen
  Round 2: Ayesha=5, Bilal=4
  Winner: Ayesha after 2 rounds
Election 2 (Snack Vote): 5 ballots, 1 round, winner Mango (3 of 5 votes)
```

## Run tests

```bash
python -m pytest tests/test_election_api.py -v
```
