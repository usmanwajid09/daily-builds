"""Unit converter API built with Flask.

In-memory, stateless service — nothing is written to disk. All responses
are JSON. Endpoints:

- ``POST /convert`` — convert a value between two units of the same
  category (``{"category", "from", "to", "value"}``). Categories:
  ``length`` (m, km, mi, ft, in, cm), ``weight`` (kg, g, lb, oz),
  ``temperature`` (C, F, K), ``volume`` (L, mL, gal, cup).
- ``GET /units`` — the units available in each category.
"""
from flask import Flask, jsonify, request

# Conversion factors to the base unit of each category (metre / kilogram /
# litre). Temperature is handled separately because it is not a simple
# ratio scale.
FACTORS = {
    "length": {"m": 1.0, "km": 1000.0, "mi": 1609.344, "ft": 0.3048,
               "in": 0.0254, "cm": 0.01},
    "weight": {"kg": 1.0, "g": 0.001, "lb": 0.45359237, "oz": 0.028349523125},
    "volume": {"L": 1.0, "mL": 0.001, "gal": 3.78541, "cup": 0.236588},
}
TEMPERATURE_UNITS = ("C", "F", "K")


def _is_number(value):
    return isinstance(value, (int, float)) and not isinstance(value, bool)


def _to_celsius(value, unit):
    if unit == "C":
        return value
    if unit == "F":
        return (value - 32.0) * 5.0 / 9.0
    return value - 273.15


def _from_celsius(value, unit):
    if unit == "C":
        return value
    if unit == "F":
        return value * 9.0 / 5.0 + 32.0
    return value + 273.15


def create_app():
    """Return a Flask app for the unit converter."""
    app = Flask(__name__)

    def _error(message, status):
        return jsonify({"error": message}), status

    @app.post("/convert")
    def convert():
        data = request.get_json(silent=True)
        if not isinstance(data, dict):
            return _error("Request body must be a JSON object", 400)
        category = data.get("category")
        from_unit = data.get("from")
        to_unit = data.get("to")
        value = data.get("value")
        if category not in FACTORS and category != "temperature":
            return _error(
                "Unknown category: expected one of length, weight, "
                "temperature, volume",
                400,
            )
        if not _is_number(value):
            return _error("value is required and must be a number", 400)
        if category == "temperature":
            if from_unit not in TEMPERATURE_UNITS or to_unit not in TEMPERATURE_UNITS:
                return _error(
                    "Unknown temperature unit: expected one of C, F, K", 400
                )
            if from_unit == "K" and value < 0:
                return _error("Kelvin temperature cannot be negative", 400)
            result = _from_celsius(_to_celsius(value, from_unit), to_unit)
            if to_unit == "K" and result < 0:
                return _error("Result would be below absolute zero", 400)
        else:
            units = FACTORS[category]
            if from_unit not in units or to_unit not in units:
                return _error(
                    f"Unknown {category} unit: expected one of "
                    + ", ".join(units),
                    400,
                )
            result = value * units[from_unit] / units[to_unit]
        return jsonify({
            "category": category,
            "from": from_unit,
            "to": to_unit,
            "value": value,
            "result": round(result, 6),
        })

    @app.get("/units")
    def list_units():
        units = {category: sorted(factors) for category, factors in FACTORS.items()}
        units["temperature"] = list(TEMPERATURE_UNITS)
        return jsonify(units)

    return app
