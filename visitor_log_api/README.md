# visitor_log_api

Visitor log API: check-in/check-out, purpose, host, currently-on-site list
and visit history. Flask + stdlib only, in-memory storage (fresh on every
`create_app()` call).

## Endpoints

| Method | Path | Description |
| --- | --- | --- |
| POST | `/visitors` | Check a visitor in `{"name", "purpose", "host", "company"?}` — 201, status `on_site` |
| GET | `/visitors` | List visits; `?status=on_site\|checked_out`, `?host=`, `?date=YYYY-MM-DD` |
| GET | `/visitors/on-site` | Visitors currently on site |
| GET | `/visitors/<id>` | Fetch one visit — 404 if unknown |
| POST | `/visitors/<id>/check-out` | Check out — 409 if already checked out; sets `check_out` and `duration_minutes` |
| DELETE | `/visitors/<id>` | Delete a visit record |
| GET | `/stats` | Total visits, currently on site, checked out |

## How to run

```bash
python visitor_log_api/demo.py
python -m pytest tests/test_visitor_log_api.py -q
```

## Example output

```
Checked in #1: Ayesha Khan (Job interview) to see Usman Wajid at 2026-11-29T04:58:16
Checked in #2: Bilal Ahmed (Delivery) to see Reception at 2026-11-29T04:58:16
Checked in #3: Sara Malik (Client meeting) to see Usman Wajid at 2026-11-29T04:58:16
Currently on site: 3 visitors
Checked out #2: Bilal Ahmed after 0 minutes on site
Second check-out -> 409 visit 2 is already checked out
Still on site: 2 visitors (Ayesha Khan, Sara Malik)
Visit history for 2026-11-29: 3 visits
Stats: 3 total visits, 2 on site, 1 checked out
```

14 tests, all passing.
