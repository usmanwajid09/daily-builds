# music_lesson_api

Flask API for music lessons (teacher/student/instrument/slot). A teacher
or student cannot hold two active lessons in the same slot (409).
In-memory store.

## Endpoints
- `POST /lessons` — `{teacher, student, instrument, slot, duration_minutes?}` → 201
- `GET /lessons?teacher=&student=&instrument=&status=` — list/filter
- `GET /lessons/<id>`
- `POST /lessons/<id>/complete` — 409 unless scheduled
- `POST /lessons/<id>/cancel` — frees the slot; 409 unless scheduled

Instruments: piano, guitar, violin, drums, flute, vocals, cello, saxophone.
Validation errors are JSON `{"error": ...}` with 400/404/409.

## Run
```
python music_lesson_api/demo.py
pytest tests/test_music_lesson_api.py
```
