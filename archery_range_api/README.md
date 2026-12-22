# archery_range_api

Archery range booking API (Flask, in-memory). Lanes are booked by
the hour; bows are rented by draw weight from stock; beginners
must book an instructor.

## Endpoints

| Method | Path | Notes |
|---|---|---|
| POST | `/lanes` | name (unique), price_per_hour, optional max_distance_m (10-90) |
| GET | `/lanes`, `/lanes/<id>` | includes confirmed booking count |
| POST | `/bows` | draw_weight (15-50 in 5lb steps), quantity — adds to stock |
| GET | `/bows` | stock by draw weight |
| POST | `/bookings` | lane_id, archer, date, start_hour, duration_hours (1-3), optional experience, instructor, bow_draw_weight |
| GET | `/bookings`, `/bookings/<id>` | filter by `lane_id`, `date` |
| POST | `/bookings/<id>/cancel` | frees the lane and bow |
| GET | `/revenue`, `/summary` | total, bow/instructor revenue, by lane/experience |

Experience: beginner (instructor required), intermediate,
advanced. Bow rental is 8; an instructor is 15 per hour.

Invalid input returns 400, unknown ids 404, and duplicate lanes,
lane clashes, bow over-stock and double-cancels 409.

## Demo

```bash
python archery_range_api/demo.py
```

## Limitations

In-memory only (state resets on restart); whole-hour start times,
no payments or recurring bookings.

## Tests

```bash
python -m pytest tests/test_archery_range_api.py -q
```
