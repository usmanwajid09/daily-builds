# Asset Tracker API

A small in-memory Flask REST API for tracking assets: register purchases,
value them with straight-line depreciation, assign them to people, and
total the whole portfolio.

## Endpoints

| Method | Route | Description |
| ------ | ----- | ----------- |
| POST | `/assets` | Register an asset (`name`, `category`, `purchase_value`, `purchase_date`, `useful_life_years`, optional `assigned_to`) |
| GET | `/assets` | List assets (optional `assigned_to`, `category`, `as_of=YYYY-MM-DD` filters) |
| GET | `/assets/<id>` | Get one asset with its current value (`as_of` optional, defaults to today) |
| POST | `/assets/<id>/assign` | Assign to a person (`assigned_to`) |
| POST | `/assets/<id>/unassign` | Clear the assignment |
| DELETE | `/assets/<id>` | Delete an asset |
| GET | `/portfolio` | Totals: purchase value, current value, depreciation, breakdown by category and by person |

Categories: `laptop`, `phone`, `furniture`, `vehicle`, `equipment`, `other`.
Depreciation is straight-line over the useful life and never drops below
Rs 0. Bad input returns `400` with a clear message; unknown ids return `404`.

## Run the demo

```bash
python asset_tracker_api/demo.py
```

## Example output

```
Registered #1: MacBook Pro 14 (laptop) bought Rs 450000 on 2024-12-01, life 5 yrs
Registered #2: Office Chair (furniture) bought Rs 60000 on 2025-12-01, life 10 yrs
Registered #3: iPhone 15 (phone) bought Rs 280000 on 2025-12-01, life 3 yrs
Asset #1 MacBook Pro 14: current value Rs 270000.0 as of 2026-12-01 (assigned to Usman)
Asset #2 Office Chair: current value Rs 54000.0 as of 2026-12-01 (assigned to Usman)
Asset #3 iPhone 15: current value Rs 186666.67 as of 2026-12-01 (assigned to nobody)
Assigned iPhone 15 to Hamza
Portfolio: 3 assets, purchase value Rs 790000, current value Rs 510666.67, depreciation Rs 279333.33
  furniture: 1 asset(s), Rs 54000.0
  laptop: 1 asset(s), Rs 270000.0
  phone: 1 asset(s), Rs 186666.67
  Hamza: 1 asset(s), Rs 186666.67
  Usman: 2 asset(s), Rs 324000.0
```

## Tests

```bash
python -m pytest tests/test_asset_tracker_api.py -q
```

8 tests: creation and exact depreciation maths, zero floor, validation
(bad category, negative value, future/bad date, empty name), assign /
unassign, list filters, portfolio totals, deletion, 404s.
