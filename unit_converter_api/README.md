# unit_converter_api

A small Flask REST API that converts values between units in four
categories: length (m, km, mi, ft, in, cm), weight (kg, g, lb, oz),
temperature (C, F, K) and volume (L, mL, gal, cup).

All data is stateless — nothing is written to disk — and every response
is JSON. Length, weight and volume convert through a base unit (metre,
kilogram, litre); temperature converts through Celsius.

## Endpoints

| Method | Path | Description |
| ------ | ---- | ----------- |
| POST | `/convert` | Convert a value: `{"category", "from", "to", "value"}` |
| GET | `/units` | Units available in each category |

Errors: `400` for an unknown category or unit, a non-numeric value, or a
negative Kelvin temperature.

## How to run

```bash
python unit_converter_api/demo.py
```

Or start the API yourself:

```python
from unit_converter_api.app import create_app
app = create_app()
app.run(port=5000)
```

Run the tests with:

```bash
python -m pytest tests/test_unit_converter_api.py -q
```

## Example output

```
Conversions:
  - 10 km = 6.213712 mi (length)
  - 6 ft = 182.88 cm (length)
  - 5 lb = 2.267962 kg (weight)
  - 100 C = 212.0 F (temperature)
  - 32 F = 273.15 K (temperature)
  - 2 gal = 7.57082 L (volume)

Available units:
  - length: cm, ft, in, km, m, mi
  - temperature: C, F, K
  - volume: L, cup, gal, mL
  - weight: g, kg, lb, oz

Unknown unit -> 400: Unknown length unit: expected one of m, km, mi, ft, in, cm
Negative Kelvin -> 400: Kelvin temperature cannot be negative
```
