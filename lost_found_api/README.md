# Lost & Found API

A small in-memory Flask REST API for a campus lost & found desk: report
lost and found items, match found items to lost reports by description
keywords and location, and run a claim workflow (pending → approved /
rejected).

## Endpoints

| Method | Route | Description |
| ------ | ----- | ----------- |
| POST | `/reports/lost` | Report a lost item (`name`, `description`, `location`, `person`, `date`) |
| POST | `/reports/found` | Report a found item (same fields) |
| GET | `/reports` | List reports (optional `kind`, `status`, `location` filters) |
| GET | `/reports/<id>` | Get one report |
| DELETE | `/reports/<id>` | Delete a report |
| GET | `/matches/<lost_id>` | Ranked found-item candidates for a lost report |
| POST | `/claims` | Claim a found item (`lost_report_id`, `found_report_id`, `claimer`); 409 if no match or already claimed |
| GET | `/claims` | List claims (optional `status` filter) |
| GET | `/claims/<id>` | Get one claim |
| POST | `/claims/<id>/approve` | Approve: item returned, lost report resolved |
| POST | `/claims/<id>/reject` | Reject: both reports reopen |
| GET | `/stats` | Counts of lost/found reports, returned items, pending claims |

Match score = shared description keywords (stopwords ignored) + 3 points
when the location matches. Bad input returns `400` with a clear message,
a claim with no match or on an already-claimed item returns `409`,
unknown ids return `404`.

## Run the demo

```bash
python lost_found_api/demo.py
```

## Example output

```
Lost report #1: Black leather wallet at FAST Lahore cafeteria (Usman, 2026-11-30)
Found report #2: Black leather wallet at FAST Lahore cafeteria (found by Ayesha)
Found report #3: Blue water bottle at FAST Lahore library (found by Bilal)
Matches for lost wallet: 1 candidate(s)
  #2 Black leather wallet — score 6, shared keywords: black, leather, wallet
Claim #1 created: lost #1 -> found #2, status pending, match score 6
Claim #1 approved
Lost report status: resolved, found report status: returned
Stats: 1 lost, 2 found, 1 returned, 0 pending claims
```

## Tests

```bash
python -m pytest tests/test_lost_found_api.py -q
```

11 tests: report creation and validation, keyword + location match
scoring, location-only matches, 400 on matching a found report, claim
approve and reject workflows, no-match and double-claim 409s, list
filters, stats, deletion.
