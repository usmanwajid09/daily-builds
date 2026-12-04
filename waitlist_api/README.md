# waitlist_api

A small Flask waitlist API: create waitlists with a capacity, join them
in priority order, promote the top entry when a spot opens, and remove
entries. Kept in memory (a fresh store per `create_app()` call, nothing
written to disk).

## Endpoints

| Method | Route | Description |
| --- | --- | --- |
| POST | `/waitlists` | Create a waitlist: `{"name", "capacity"}` |
| GET | `/waitlists` | List waitlists |
| GET | `/waitlists/<id>` | Fetch one waitlist with its entries in order |
| POST | `/waitlists/<id>/join` | Join: `{"name", "email", "priority"?}` |
| POST | `/waitlists/<id>/promote` | Promote the top (position 1) waiting entry |
| DELETE | `/waitlists/<id>/entries/<entry_id>` | Remove an entry (leave the waitlist) |
| GET | `/waitlists/<id>/entries` | List waiting entries in order with positions |

## Ordering

VIP entries come before standard entries; within the same priority,
first-come-first-served (`joined_at` order). `position` is 1-based in
that order and re-numbered after every promotion or removal. A
waitlist holds at most `capacity` waiting entries.

Promoted and removed entries keep their record on the waitlist with
`status` `"promoted"` / `"removed"` and `position` `null` — they no
longer hold a place in line.

## Validation

Missing/empty `name`, a non-integer `capacity` below 1, an `email`
without `@`, or a bad `priority` returns JSON `400`. An unknown
waitlist or entry returns JSON `404`. A duplicate email on the same
waitlist, joining a full waitlist, or promoting an empty waitlist
returns JSON `409`.

## Run

```bash
python waitlist_api/demo.py
python -m pytest tests/test_waitlist_api.py -v
```

## Example output

```
Created waitlist #1: 'Friday dinner' (capacity 3)
Ali joined at position 1 (priority standard)
Sara (VIP) joined at position 1 — jumps ahead of Ali
Omar joined at position 3
Duplicate email rejected: 409 {'error': 'ali@example.com is already on this waitlist'}
Joining a full waitlist rejected: 409 {'error': "waitlist 'Friday dinner' is full (capacity 3)"}
Waiting order: 1. Sara (vip), 2. Ali (standard), 3. Omar (standard)
Promoted: Sara (was position 1, now promoted)
After promotion: 1. Ali, 2. Omar
Removed: Omar (status removed)
After removal: 1. Ali
```
