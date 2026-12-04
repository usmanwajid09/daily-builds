# crowdfunding_api

A small Flask crowdfunding API: create campaigns with a funding goal
and a deadline, then pledge toward them. Kept in memory (a fresh
store per `create_app()` call, nothing written to disk).

## Endpoints

| Method | Route | Description |
| --- | --- | --- |
| POST | `/campaigns` | Create a campaign: `{"title", "description"?, "goal", "deadline"}` |
| GET | `/campaigns` | List campaigns; `?status=` filter (`active` \| `funded` \| `expired`) |
| GET | `/campaigns/<id>` | Fetch one campaign |
| POST | `/campaigns/<id>/pledges` | Pledge: `{"backer", "amount"}` |
| GET | `/campaigns/<id>/pledges` | List a campaign's pledges, newest first |

New campaigns start `active` with `raised` 0 and `percent_funded`
0.0. A pledge that brings `raised` up to the goal flips the campaign
to `funded`. A campaign whose deadline has passed reports as
`expired` (computed at read time; a pledge attempt after the deadline
also flips the stored status and is rejected with `409`). A funded
campaign stays `funded` even after its deadline passes.

## Rules

- `goal` and `amount` must be numbers greater than 0; `title` and
  `backer` must be non-empty strings; `deadline` must be an ISO 8601
  datetime string in the future (naive datetimes are read as UTC).
- A pledge larger than the remaining amount is rejected with `400`
  (`"pledge exceeds remaining amount; X remaining"`) — pledges never
  over-fund a campaign.
- Pledging to a funded campaign or an expired campaign returns `409`.
- Missing/invalid fields return JSON `400`; an unknown campaign
  returns JSON `404`.

## Run

```bash
python crowdfunding_api/demo.py
python -m pytest tests/test_crowdfunding_api.py -v
```

## Example output

```
Created campaign #1: 'Community Garden' (goal 1000, status active, 0.0% funded)
Pledge #1: Ayesha pledged 250
After first pledge: raised 250 of 1000 -> 25.0% funded
Over-pledge (800, only 750 remaining) rejected: 400 {'error': 'pledge exceeds remaining amount; 750 remaining'}
Pledge #2: Bilal pledged 750 (the exact remaining amount)
After second pledge: raised 1000 of 1000 -> 100.0% funded, status funded
Pledge to a funded campaign rejected: 409 {'error': 'campaign is already funded'}
Backers (newest first): [('Bilal', 750), ('Ayesha', 250)]
Past-deadline campaign reports status: expired
Pledge after deadline rejected: 409 {'error': 'campaign deadline has passed'}
Funded campaigns: 1 (['Community Garden'])
```
