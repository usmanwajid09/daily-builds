# coupon_api

A small Flask discount-coupon API with validation and redemption,
kept in memory (a fresh store per `create_app()` call, nothing written
to disk). Codes are stored uppercased, so lookups are case-insensitive.

## Endpoints

| Method | Route | Description |
| --- | --- | --- |
| POST | `/coupons` | Create a coupon: `{"code", "discount_type": "percent" \| "fixed", "discount_value", "expires_at"?, "usage_limit"?}` |
| GET | `/coupons` | List coupons |
| GET | `/coupons/<code>` | Fetch one coupon |
| POST | `/coupons/<code>/validate` | Validate against a cart: `{"cart_total": number > 0}` |
| POST | `/coupons/<code>/redeem` | Validate and use the coupon once |
| DELETE | `/coupons/<code>` | Delete a coupon |

New coupons start with `uses = 0` and `active = true`. `expires_at` is
an optional ISO 8601 datetime string; without it the coupon never
expires. `usage_limit` is an optional integer >= 1; without it usage
is unlimited.

## Discount math

- Percent: `discount = round(cart_total * value / 100, 2)`
- Fixed: `discount = min(value, cart_total)` — the final total is
  never negative
- `final_total = cart_total - discount`, rounded to 2dp

`POST /validate` returns `{"code", "valid": true, "discount",
"final_total"}`. `POST /redeem` returns the same payload plus
`uses` and `uses_remaining` (`null` when unlimited) and increments
`uses` by 1 on success only.

Validation: a missing/empty `code`, a bad `discount_type`, a
`discount_value` <= 0 (or > 100 for percent), a bad `expires_at`, or
a `usage_limit` < 1 returns JSON `400`. A duplicate code returns
`409`. An unknown code returns `404`; an expired coupon or one whose
usage limit is exhausted returns `409` on validate/redeem.

## Run

```bash
python coupon_api/demo.py
python -m pytest tests/test_coupon_api.py -v
```

Example output (`demo.py`):

```
Created coupon WELCOME10: 10% off, usage_limit 2, uses 0, active True
Created coupon FLAT50: $50 off, expires 2099-12-31T23:59:59Z
Duplicate code (different case) rejected: 409 {'error': 'coupon WELCOME10 already exists'}
Validate WELCOME10 on $250 cart: discount $25.0, final total $225.0
Validate FLAT50 on $30 cart: discount $30 (capped at cart total), final total $0
Redeem WELCOME10 #1 on $100 cart: discount $10.0, uses 1, uses_remaining 1
Redeem WELCOME10 #2 on $100 cart: discount $10.0, uses 2, uses_remaining 0
Third redeem (limit 2) rejected: 409 {'error': 'coupon WELCOME10 usage limit exhausted'}
Expired coupon OLD rejected: 409 {'error': 'coupon OLD has expired'}
Unknown code rejected: 404 {'error': 'coupon NOPE not found'}
Bad cart_total rejected: 400 {'error': 'cart_total is required and must be a number > 0'}
Deleted coupon: {'deleted': 'FLAT50'}
Coupons left: ['OLD', 'WELCOME10']
```
