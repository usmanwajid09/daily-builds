# support_ticket_api

A small Flask support-ticket API with a guarded status workflow,
assignees, and SLA breach detection, kept in memory (a fresh store per
`create_app()` call, nothing written to disk).

## Endpoints

| Method | Route | Description |
| --- | --- | --- |
| POST | `/tickets` | Create a ticket: `{"title", "description"?, "priority"?, "assignee"?, "created_at"?}` |
| GET | `/tickets` | List tickets; `?status=`, `?priority=`, `?assignee=` filters |
| GET | `/tickets/sla-breached` | List tickets past their SLA deadline |
| GET | `/tickets/<id>` | Fetch one ticket |
| PUT | `/tickets/<id>` | Update title, description, priority and/or assignee |
| POST | `/tickets/<id>/status` | Move a ticket: `{"status": str}` |
| POST | `/tickets/<id>/assign` | Assign a ticket: `{"assignee": str}` |
| DELETE | `/tickets/<id>` | Delete a ticket |

New tickets start `open` with default priority `medium` and
`created_at` set to the current UTC time (ISO-8601).

## Status workflow

```
open -> in_progress -> resolved -> closed
open -> closed            (direct close allowed)
in_progress -> open       (send back)
resolved -> in_progress   (reopen)
closed -> (terminal)
```

Any other transition returns JSON `400` naming the allowed moves from
the current status; an unknown status value also returns `400`.
`PUT` refuses a `status` field — status changes go through `/status`.

## SLA breach detection

`GET /tickets/sla-breached` returns tickets whose status is `open` or
`in_progress` and whose age exceeds the SLA for their priority:

| Priority | SLA |
| --- | --- |
| urgent | 4 hours |
| high | 24 hours |
| medium | 72 hours |
| low | 120 hours |

Each returned ticket includes `"sla_breached": true` and
`"age_hours"` (rounded to 2 decimals). Resolved/closed tickets are
never breached.

`POST /tickets` accepts an optional `created_at` (ISO-8601 datetime)
so tests can create tickets with a past timestamp; without it the
current UTC time is used.

Validation: missing/empty `title`, a bad `priority`/`status`/
`assignee`/`created_at`, or a `status` field in `PUT` returns JSON
`400`; an unknown ticket returns JSON `404`.

## Run

```bash
python support_ticket_api/demo.py
python -m pytest tests/test_support_ticket_api.py -v
```

## Example output

```
Created ticket #1: 'Login page crashes on Safari' (priority high, status open, created_at 2026-12-04T04:47:00+00:00)
Ticket #1 assigned to ali
Ticket #1 -> in_progress
Ticket #1 -> resolved
Ticket #1 -> closed
Reopening a closed ticket rejected: 400 {'error': 'cannot move ticket from closed to in_progress; allowed: none (ticket is closed)'}
Created old urgent ticket #2 (10h old, SLA 4h), old low ticket #3 (10h old, SLA 120h), fresh urgent ticket #4
SLA-breached tickets: 1
  #2 'Payment gateway down' (urgent, age 10.0h, sla_breached=True)
Deleted ticket: {'deleted': 3}
Tickets remaining: 3
```
