# loan_calculator_api

A small Flask REST API that calculates loan repayments: the monthly EMI
(equated monthly instalment), total interest and total payment, plus a
full monthly amortisation schedule showing the principal part, interest
part and remaining balance of every payment.

All data lives in memory — nothing is written to disk — and every
response is JSON. A 0% annual rate is handled as a straight split of the
principal; the final schedule month is adjusted so the balance ends at
exactly 0.

## Endpoints

| Method | Path | Description |
| ------ | ---- | ----------- |
| POST | `/loans` | Create a loan: `{"principal", "annual_rate", "years"}` |
| GET | `/loans` | List loans |
| GET | `/loans/<id>` | One loan |
| GET | `/loans/<id>/schedule` | Monthly amortisation schedule |

Errors: `400` for principal not greater than 0, a negative rate, or
years not greater than 0; `404` for an unknown loan id.

## How to run

```bash
python loan_calculator_api/demo.py
```

Or start the API yourself:

```python
from loan_calculator_api.app import create_app
app = create_app()
app.run(port=5000)
```

Run the tests with:

```bash
python -m pytest tests/test_loan_calculator_api.py -q
```

## Example output

```
Loan 1: principal 500000 at 12% for 5 years
  Monthly EMI: 11122.22
  Total interest: 167333.2
  Total payment: 667333.2

Amortisation schedule (60 months):
  - month 1: payment 11122.22, principal 6122.22, interest 5000.0, balance 493877.78
  - month 2: payment 11122.22, principal 6183.44, interest 4938.78, balance 487694.34
  - month 60: payment 11122.53, principal 11012.41, interest 110.12, balance 0.0

Zero principal -> 400: principal is required and must be greater than 0
Unknown loan -> 404: No loan with id 99
```
