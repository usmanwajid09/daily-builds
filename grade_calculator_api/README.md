# grade_calculator_api

A small Flask REST API that computes a weighted GPA on the 4.0 scale
from a list of courses. Each course has a name, credit hours, and a
grade given either as a letter (A, B, C, D, F) or as a percentage
(0–100, mapped 90+ A, 80+ B, 70+ C, 60+ D, below 60 F).

All data lives in memory — nothing is written to disk — and every
response is JSON.

## Endpoints

| Method | Path | Description |
| ------ | ---- | ----------- |
| POST | `/courses` | Add a course: `{"name", "credits", "grade"}` |
| GET | `/gpa` | Weighted GPA, total credits, and per-course grade points |

Errors: `400` for a bad grade letter, a percentage outside 0–100, or
credits that are not greater than 0.

## How to run

```bash
python grade_calculator_api/demo.py
```

Or start the API yourself:

```python
from grade_calculator_api.app import create_app
app = create_app()
app.run(port=5000)
```

Run the tests with:

```bash
python -m pytest tests/test_grade_calculator_api.py -q
```

## Example output

```
Added courses:
  - Data Structures: 3 credits, grade A (4.0 points)
  - Operating Systems: 4 credits, grade B (3.0 points)
  - Databases: 3 credits, grade B (3.0 points)
  - Compiler Construction: 3 credits, grade C (2.0 points)

Weighted GPA: 3.0 over 13 credits

Bad grade letter -> 400: grade must be a letter A-F or a percentage between 0 and 100
Percentage out of range -> 400: grade must be a letter A-F or a percentage between 0 and 100
```
