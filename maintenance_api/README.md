# maintenance_api

Maintenance request API: requests with category and priority, a status
workflow (open -> in_progress -> resolved), assignment and overdue flagging.
Flask + stdlib only, in-memory storage (fresh on every `create_app()` call).

## Endpoints

| Method | Path | Description |
| --- | --- | --- |
| POST | `/requests` | Create a request `{"title", "description"?, "category", "priority", "due_date"?}` — categories: plumbing, electrical, hvac, carpentry, cleaning, other; priorities: low, medium, high, urgent |
| GET | `/requests` | List requests; `?status=`, `?category=`, `?priority=`, `?assignee=` filters |
| GET | `/requests/overdue` | Requests past their due date that are not resolved yet |
| GET | `/requests/<id>` | Fetch one request — 404 if unknown |
| PUT | `/requests/<id>` | Update title / description / category / priority / due_date |
| POST | `/requests/<id>/assign` | Assign `{"assignee"}` — an open request moves to `in_progress` |
| POST | `/requests/<id>/status` | Move status `{"status"}` — allowed: open -> in_progress \| resolved, in_progress -> resolved \| open; resolved is terminal (400 otherwise, 409 for the same status) |
| DELETE | `/requests/<id>` | Delete a request |
| GET | `/stats` | Counts by status plus the overdue count |

## How to run

```bash
python maintenance_api/demo.py
python -m pytest tests/test_maintenance_api.py -q
```

## Example output

```
Created request #1: Leaking kitchen tap (plumbing, high, due 2026-11-28)
Created request #2: Flickering hallway light (electrical, medium, due 2026-12-06)
Created request #3: AC not cooling (hvac, urgent, due 2026-12-06)
Assigned #1 to Ahmed the plumber: status moved to in_progress
Request #2 moved open -> resolved
Reopening a resolved request -> 400 cannot move request 2 from resolved to in_progress
Overdue requests: 1 — Leaking kitchen tap (due 2026-11-28, status in_progress)
Stats: 3 requests, 1 open, 1 in progress, 1 resolved, 1 overdue
```

15 tests, all passing.
