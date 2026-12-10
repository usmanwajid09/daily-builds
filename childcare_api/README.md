# childcare_api

Flask API for childcare enrolment: children aged 0–5 are placed in
an age-group room (infant 0–1, toddler 2–3, preschool 4–5), each
with its own capacity (defaults 4/6/8, overridable via
`create_app(capacities=...)`). A full room waitlists new children;
withdrawing an enrolled child promotes the longest-waiting child
in that room. In-memory store.

## Endpoints
- `POST /children` — `{name, age, guardian_name}` → 201, status `enrolled` or `waitlisted` (409 on duplicate registration)
- `GET /children?status=&age_group=`, `GET /children/<id>`
- `POST /children/<id>/withdraw` — promotes the waitlist head, returned as `promoted`
- `GET /roster` (enrolled, grouped by age group), `GET /waitlist`, `GET /summary`

Validation errors are JSON `{"error": ...}` with 400/404/409.

## Run
```
python childcare_api/demo.py
pytest tests/test_childcare_api.py
```
