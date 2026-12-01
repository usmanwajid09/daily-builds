# Blood Donor API

A small in-memory Flask REST API for a blood donor registry: register
donors by blood group, find compatible donors for a recipient, and enforce
the 56-day minimum gap between donations.

## Endpoints

| Method | Route | Description |
| ------ | ----- | ----------- |
| POST | `/donors` | Register a donor (`name`, `blood_group`, `phone`, `city`, optional `last_donation_date`) |
| GET | `/donors` | List donors (optional `blood_group`, `city`, `eligible=true`, `as_of` filters) |
| GET | `/donors/<id>` | Get one donor with eligibility |
| DELETE | `/donors/<id>` | Remove a donor |
| POST | `/donors/<id>/donate` | Record a donation (`date`, defaults to today); 409 if under 56 days |
| GET | `/donors/<id>/eligible` | Eligibility check with next eligible date |
| GET | `/match/<blood_group>` | Compatible eligible donors for a recipient group (universal O- donors first; `eligible_only=false` to include ineligible, `city` to filter) |
| GET | `/stats` | Donor counts, eligible counts, total donations, breakdown by group |

Compatibility follows the standard transfusion table (e.g. an A+ recipient
can receive O-, O+, A-, A+; an AB+ recipient can receive any group).
Bad input returns `400` with a clear message, a too-soon donation returns
`409`, unknown ids return `404`.

## Run the demo

```bash
python blood_donor_api/demo.py
```

## Example output

```
Registered #1: Ayesha Khan (O-) in Lahore, last donation: never
Registered #2: Bilal Ahmed (A+) in Lahore, last donation: 2026-09-01
Registered #3: Sara Malik (B+) in Karachi, last donation: never
Registered #4: Danish Raza (O+) in Lahore, last donation: 2026-11-20
Recipient A+: compatible groups A+, A-, O+, O- -> 2 eligible donor(s): Ayesha Khan (O-), Bilal Ahmed (A+)
Recipient AB+: compatible groups A+, A-, AB+, AB-, B+, B-, O+, O- -> 3 eligible donor(s): Ayesha Khan (O-), Bilal Ahmed (A+), Sara Malik (B+)
Danish Raza eligible? False — only 11 days since last donation on 2026-11-20; must wait 45 more day(s); next eligible 2027-01-15
Donating again on 2026-12-01: 409 donor is not eligible to donate yet: only 11 days since last donation on 2026-11-20; must wait 45 more day(s)
Ayesha Khan donated on 2026-12-01: total donations now 1, last donation 2026-12-01
Registry: 4 donors, 2 eligible, 3 donations recorded
  A+: 1/1 eligible
  B+: 1/1 eligible
  O+: 0/1 eligible
  O-: 0/1 eligible
```

## Tests

```bash
python -m pytest tests/test_blood_donor_api.py -q
```

9 tests: creation and group normalisation, validation (bad group, empty
name, future last donation), compatibility matching per group, ineligible
exclusion, the exact 56-day boundary (56 days eligible, 55 not),
donation recording with the 409 gap rule, list filters, stats, deletion.
