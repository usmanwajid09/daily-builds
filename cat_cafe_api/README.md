# cat_cafe_api

Flask cat-cafe API: resident cats, timed visit bookings with a shared
capacity per slot, adoption applications, and a revenue summary.
`create_app(capacity_per_slot=12, visit_price_per_person=12.0)` —
invalid constructor arguments raise `ValueError`.

## Endpoints

| Method | Path | Notes |
| --- | --- | --- |
| POST | `/cats` | `{name, breed?, age_years, adoption_fee?, available_for_adoption?}` → 201; duplicate name 409 |
| GET | `/cats`, `/cats/<id>` | list / one cat (`status`: `resident`/`adopted`) |
| POST | `/visits` | `{visitor_name, date, slot, party_size}` → 201; slots `10:00 12:00 14:00 16:00 18:00`; overflowing the slot capacity → 409 |
| GET | `/visits`, `/visits/<id>` | list / one visit |
| POST | `/visits/<id>/cancel` | frees the seats; cancelling twice → 409 |
| POST | `/adoption-applications` | `{cat_id, applicant_name, email}` → 201; adopted/permanent-resident cat or an already-pending application → 409 |
| GET | `/adoption-applications`, `/adoption-applications/<id>` | list / one application |
| POST | `/adoption-applications/<id>/approve` | cat becomes `adopted`; deciding twice → 409 |
| POST | `/adoption-applications/<id>/reject` | frees the cat for a new application |
| GET | `/summary` | cats/adopted, visits/guests, pending applications, visit + adoption revenue |

Validation failures return `400 {"error": ...}`; unknown
cats/visits/applications/routes return JSON `404`.

## Demo

```bash
python cat_cafe_api/demo.py
```

## Tests

```bash
python -m pytest tests/test_cat_cafe_api.py -q
```
