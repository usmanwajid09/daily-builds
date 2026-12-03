# parcel_tracker_api

A small Flask REST API for parcel tracking: create a parcel (a tracking
number is assigned automatically), add tracking events as the parcel
moves, and read back the parcel with its full event timeline.

Statuses move forward only:
`created -> picked_up -> in_transit -> out_for_delivery -> delivered`.
Adding an event for an earlier status than the parcel's current one is
rejected; repeating the current status (e.g. a second `in_transit`
scan at a new location) is allowed.

All data lives in memory — nothing is written to disk — and every
response is JSON.

## Endpoints

| Method | Path | Description |
| ------ | ---- | ----------- |
| POST | `/parcels` | Create a parcel: `{"recipient", "destination", "weight_kg"}` |
| GET | `/parcels` | List parcels; optional `?status=` filter |
| GET | `/parcels/<id>` | One parcel with its event timeline |
| POST | `/parcels/<id>/events` | Add an event: `{"status", "location"}` |

Errors: `400` for a bad status, a missing location, or weight not
greater than 0; `404` for an unknown parcel; `409` for a backward
status transition.

## How to run

```bash
python parcel_tracker_api/demo.py
```

Or start the API yourself:

```python
from parcel_tracker_api.app import create_app
app = create_app()
app.run(port=5000)
```

Run the tests with:

```bash
python -m pytest tests/test_parcel_tracker_api.py -q
```

## Example output

```
Created parcel PKG-000001 for Usman Wajid -> Lahore (2.5 kg, status: created)
  - picked_up at Vehari Hub (now: picked_up)
  - in_transit at Lahore Depot (now: in_transit)
  - out_for_delivery at Lahore (now: out_for_delivery)

Timeline for PKG-000001:
  - picked_up at Vehari Hub
  - in_transit at Lahore Depot
  - out_for_delivery at Lahore

Backward move -> 409: Cannot move parcel backwards from out_for_delivery to picked_up
Delivered: delivered
Parcels with status 'delivered': 1
Unknown parcel -> 404: No parcel with id 99
```
