# Freelance Gig API

A small in-memory Flask REST API for a freelance gig board: post gigs with
a budget, submit bids, award one bid (the gig closes and the other bids
are rejected), and track per-freelancer earnings.

## Endpoints

| Method | Route | Description |
| ------ | ----- | ----------- |
| POST | `/gigs` | Post a gig (`title`, `description`, `budget`, `client`) |
| GET | `/gigs` | List gigs (optional `status`, `client` filters) |
| GET | `/gigs/<id>` | Get one gig with bids sorted by amount |
| POST | `/gigs/<id>/cancel` | Cancel an open gig (pending bids become rejected) |
| POST | `/gigs/<id>/bids` | Submit a bid (`freelancer`, `amount`, `proposal`); one bid per freelancer per gig |
| GET | `/gigs/<id>/bids` | List a gig's bids, cheapest first |
| POST | `/gigs/<id>/award` | Award a bid (`bid_id`); gig closes, other bids rejected |
| GET | `/freelancers/<name>/bids` | All bids by a freelancer |
| GET | `/freelancers/<name>/earnings` | Awarded gigs and total earnings for a freelancer |
| GET | `/stats` | Gig/bid counts and total awarded value |

Bad input returns `400` with a clear message, bidding or awarding on a
closed gig and duplicate bids return `409`, unknown ids and bids from
another gig return `404`.

## Run the demo

```bash
python freelance_gig_api/demo.py
```

## Example output

```
Posted gig #1: Build a restaurant booking website — budget Rs 120000 (client NovaStack)
Bid #1: Usman Wajid bid Rs 95000 — MERN stack, delivered in 2 weeks
Bid #2: Ayesha Khan bid Rs 110000 — Next.js + booking calendar, 3 weeks
Bid #3: Bilal Ahmed bid Rs 80000 — React + Flask booking API, 2 weeks
Gig has 3 bids; lowest bid Rs 80000
Gig #1 awarded to bid #3 — status awarded
  Bid #3 Bilal Ahmed: Rs 80000 — accepted
  Bid #1 Usman Wajid: Rs 95000 — rejected
  Bid #2 Ayesha Khan: Rs 110000 — rejected
Bilal Ahmed: 1 awarded gig(s), total earnings Rs 80000
Usman Wajid: 0 awarded gig(s), total earnings Rs 0
Board: 1 gig(s), 0 open, 1 awarded, 3 bids, Rs 80000 awarded value
```

## Tests

```bash
python -m pytest tests/test_freelance_gig_api.py -q
```

9 tests: gig creation and validation, bids sorted by amount, duplicate
bid 409, award closes the gig and rejects other bids, awarding a bid from
another gig 404, per-freelancer earnings across two gigs, cancel rejects
pending bids, list filters and stats.
