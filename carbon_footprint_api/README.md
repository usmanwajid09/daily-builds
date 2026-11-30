# Carbon Footprint API

A small in-memory Flask REST API that logs everyday activities, converts
them to kg CO2e using emission factors, and totals them by day or week.

## Emission factors (kg CO2e per unit)

| Category | Unit | Factor |
| -------- | ---- | ------ |
| car | km | 0.21 |
| bus | km | 0.089 |
| flight | km | 0.255 |
| electricity | kwh | 0.5 |
| natural_gas | m3 | 2.0 |
| beef | kg | 27.0 |
| chicken | kg | 6.9 |
| waste | kg | 0.45 |

## Endpoints

| Method | Route | Description |
| ------ | ----- | ----------- |
| GET | `/factors` | List all emission factors |
| POST | `/activities` | Log an activity (`category`, `amount`, `date`, `description`) |
| GET | `/activities` | List activities (optional `?category=` / `?date=`) |
| GET | `/activities/<id>` | Get one activity |
| DELETE | `/activities/<id>` | Delete an activity |
| GET | `/summary/daily?date=YYYY-MM-DD` | Total kg CO2e for one day, by category |
| GET | `/summary/weekly?start=YYYY-MM-DD` | Total kg CO2e for the 7 days from `start` |

Unknown categories, non-positive amounts, and bad dates return `400`;
unknown ids return `404`.

## Run the demo

```bash
python carbon_footprint_api/demo.py
```

## Example output

```
Logged #1: 25 km car on 2026-11-30 = 5.25 kg CO2e
Logged #2: 8 kwh electricity on 2026-11-30 = 4.0 kg CO2e
Logged #3: 12 km bus on 2026-11-29 = 1.068 kg CO2e
Logged #4: 0.5 kg beef on 2026-11-29 = 13.5 kg CO2e
Daily total for 2026-11-30: 9.25 kg CO2e across 2 activities
  car: 5.25 kg CO2e
  electricity: 4.0 kg CO2e
Weekly total (2026-11-30 to 2026-12-06): 9.25 kg CO2e across 2 activities
```

Note: the week starts Monday 2026-11-30, so the 2026-11-29 (Sunday)
activities belong to the previous week and are not in the weekly total.

## Tests

```bash
python -m pytest tests/test_carbon_footprint_api.py -q
```

8 tests: factor listing, CO2 calculation, unknown-category/amount/date
validation, daily totals by category, weekly 7-day window (previous-week
activities excluded), summary validation, filtering and deletion + 404s.
