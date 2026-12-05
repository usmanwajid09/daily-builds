# Complaint API

A tiny REST complaint API built with Flask. Complaints live in an
in-memory store (fresh on every app start — nothing is written to
disk), so it is ideal for learning REST patterns and for testing with
Flask's test client.

## Why

Complaint handling is a classic CRUD + workflow problem: file it,
triage it, move it through a fixed status pipeline, and watch whether
it is answered within its SLA. This app shows the shape of it — JSON
in, JSON out, proper status codes, validation everywhere — without a
database getting in the way.

## Usage

```bash
pip install -r requirements.txt
python complaint_api/demo.py
```

The demo files three complaints (one of them an old urgent one, past
its SLA), rejects an invalid category, moves one complaint to
`in_progress`, rejects a skipped transition, and prints the summary.

To run the app for real:

```bash
flask --app "complaint_api.app:create_app" run
```

## API

| Method | Route | Description |
| ------ | ----- | ----------- |
| GET | `/complaints` | List complaints; filter with `?status=` and `?category=` |
| POST | `/complaints` | File a complaint: `{"title": str, "description": str?, "category": str, "priority": str, "created_at": str?}` |
| GET | `/complaints/summary` | Counts per category and per status, plus total and total breached |
| GET | `/complaints/<id>` | Fetch one complaint |
| PATCH | `/complaints/<id>` | Move status forward: `{"status": str}` |
| DELETE | `/complaints/<id>` | Delete a complaint |

A complaint looks like:

```json
{
  "id": 1,
  "title": "Wrong amount charged",
  "description": "Charged twice for the same order.",
  "category": "billing",
  "priority": "high",
  "status": "open",
  "created_at": "2026-12-05T09:50:00Z",
  "sla_hours": 24,
  "sla_breached": false
}
```

### Categories and priorities

- Category: `billing`, `service`, `product`, `delivery`, `other`
- Priority: `low`, `medium`, `high`, `urgent`

Invalid values return `400` with `{"error": "..."}`.

### Status workflow

Forward transitions only:

```
open -> in_progress -> resolved -> closed
```

Skipping a step, going backwards, or repeating the current status
returns `400`; an unknown status value also returns `400`. Unknown
complaint ids return `404`.

### SLA

SLA hours by priority: `urgent` 4h, `high` 24h, `medium` 72h, `low`
120h. A complaint is `sla_breached: true` when it is still unresolved
(`open` or `in_progress`) and its age exceeds its SLA. Age is computed
from `created_at`. On creation you may supply an optional `created_at`
ISO 8601 timestamp (default: now, UTC); an unparseable value returns
`400`. Resolved and closed complaints are never flagged as breached.

## Run tests

```bash
python -m pytest tests/test_complaint_api.py -v
```

## Example output

```
Filed complaint #1: Wrong amount charged (high, SLA 24h, breached=False)
Filed complaint #2: App crashes on checkout (urgent, SLA 4h, breached=True)
Listed 3 complaints
Billing complaints: 1
Complaint #1 moved to: in_progress
Skipped transition rejected: 400 {'error': 'invalid status transition: in_progress -> closed; ...'}
Summary: total=3, by_category={'billing': 1, 'service': 1, 'product': 0, 'delivery': 1, 'other': 0}, by_status={'open': 2, 'in_progress': 1, 'resolved': 0, 'closed': 0}, total_breached=1
```
