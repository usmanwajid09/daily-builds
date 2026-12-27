# Pool Cleaning API

A small Flask API for a pool-cleaning service: pool-size tiers,
chemical add-ons, recurring-plan discounts, and a technician daily
visit cap.

## Pricing rules

Price = (tier + add-ons) − recurring discount.

| Pool size | Visit price |
| --- | --- |
| small | $80 |
| medium | $110 |
| large | $150 |

| Add-on | Price |
| --- | --- |
| chlorine | $25 |
| algaecide | $20 |
| salt_topup | $30 |
| filter_clean | $35 |

Recurring discount: `weekly` 20%, `biweekly` 10%, `one_time` 0%.

## Endpoints

| Method | Path | Description |
| --- | --- | --- |
| GET | `/health` | Health check |
| GET | `/pricing` | Tiers, add-ons, discounts |
| POST | `/technicians` | Add technician (`name`, optional `daily_cap`, default 5) |
| GET | `/technicians` | List technicians |
| POST | `/visits` | Book visit (`customer`, `pool_size`, optional `addons`, `frequency`, `date`, `technician_id`) |
| GET | `/visits?status=` | List visits |
| GET | `/visits/<id>` | One visit |
| POST | `/visits/<id>/assign` | Assign `technician_id` (409 if daily cap reached) |
| POST | `/visits/<id>/complete` | Complete a booked visit |
| POST | `/visits/<id>/cancel` | Cancel a booked visit (frees the slot) |
| GET | `/summary` | Counts, booked value, revenue, recurring customers |

Errors: `400` validation, `404` unknown visit/technician, `409` daily
cap reached or bad state transition.

## Run

```bash
cd ~/workspace/daily-builds
~/workspace/db-venv/bin/python -m pool_cleaning_api.demo
~/workspace/db-venv/bin/python -m pytest tests/test_pool_cleaning_api.py -q
```
