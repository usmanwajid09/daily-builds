# zoo_api

Flask API for a zoo: enclosures with animal capacity (full enclosures
return 409), animals with diet/age, a feeding schedule (same animal at
the same date/hour returns 409) with completion tracking, visitor tickets
by category (adult $18, child $9, senior $13, family $45), cancellations,
and a revenue breakdown by category.

## Endpoints
- `POST /enclosures` `{name, habitat?, capacity_animals}` — 409 on duplicate name
- `GET /enclosures`, `GET /enclosures/<id>`
- `POST /animals` `{name, species, enclosure_id, diet?, age_years?}` — 404 unknown enclosure, 409 full/duplicate
- `GET /animals?species=&enclosure_id=`, `GET /animals/<id>`
- `POST /feedings` `{animal_id, date, time_hour, food, amount_kg}` — 409 on clash
- `GET /feedings?animal_id=&date=`, `POST /feedings/<id>/complete`
- `POST /tickets` `{visitor, date, category?, quantity?}`
- `GET /tickets?date=`, `GET /tickets/<id>`, `POST /tickets/<id>/cancel`
- `GET /revenue`

Run: `python -m zoo_api.demo` · Tests: `pytest tests/test_zoo_api.py -q`

Demo result: Big Cat House holds Simba and Nala (2/6), a 09:00 feeding is
scheduled and completed, a second 09:00 feeding for Simba is rejected
with 409, and family + 2 child tickets bring in $63.
