# Study Group API

A small in-memory Flask REST API for study groups: members and scheduled
study sessions.

## Endpoints

| Method | Route | Description |
| ------ | ----- | ----------- |
| POST | `/groups` | Create a group (`name`, `subject`, `max_members`) |
| GET | `/groups` | List groups (optional `?subject=`) |
| GET | `/groups/<id>` | Get a group with members and sessions |
| DELETE | `/groups/<id>` | Delete a group |
| POST | `/groups/<id>/members` | Join a group (`name`, `email`) |
| DELETE | `/groups/<id>/members/<member_id>` | Leave a group |
| POST | `/groups/<id>/sessions` | Schedule a session (`topic`, `date`, `start_time`, `duration_minutes`) |
| GET | `/groups/<id>/sessions` | List sessions, sorted by date/time |

Joining with an email already in the group returns `409`; a full group
returns `409`. Scheduling a session at a time already taken in the group
returns `409`. Bad input returns `400`; unknown ids return `404`.

## Run the demo

```bash
python study_group_api/demo.py
```

## Example output

```
Created group #1: Compiler Crew (Compiler Construction, max 5 members)
Joined #1: Usman (usman@example.com)
Joined #2: Ayesha (ayesha@example.com)
Joined #3: Bilal (bilal@example.com)
Scheduled session #1: Lexical Analysis on 2026-12-02 at 18:00 (90 min)
Scheduled session #2: Parsing Practice on 2026-12-05 at 18:00 (90 min)
Group 'Compiler Crew' now has 3 members and 2 sessions scheduled
```

## Tests

```bash
python -m pytest tests/test_study_group_api.py -q
```

8 tests: group creation/filtering, duplicate-member and full-group rejection
(409), bad-email rejection, session scheduling and clash rejection, bad
date/time validation, 404s, leave/delete.
