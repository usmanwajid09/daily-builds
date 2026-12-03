"""Demo for unit_converter_api: converts values in every category and
shows the validation errors. Run from the repo root:

    python unit_converter_api/demo.py
"""
import os
import sys

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))

from unit_converter_api.app import create_app


def main():
    app = create_app()
    app.config["TESTING"] = True
    client = app.test_client()

    conversions = [
        {"category": "length", "from": "km", "to": "mi", "value": 10},
        {"category": "length", "from": "ft", "to": "cm", "value": 6},
        {"category": "weight", "from": "lb", "to": "kg", "value": 5},
        {"category": "temperature", "from": "C", "to": "F", "value": 100},
        {"category": "temperature", "from": "F", "to": "K", "value": 32},
        {"category": "volume", "from": "gal", "to": "L", "value": 2},
    ]
    print("Conversions:")
    for payload in conversions:
        result = client.post("/convert", json=payload).get_json()
        print(f"  - {result['value']} {result['from']} = {result['result']} "
              f"{result['to']} ({result['category']})")

    units = client.get("/units").get_json()
    print("\nAvailable units:")
    for category, names in units.items():
        print(f"  - {category}: {', '.join(names)}")

    bad_unit = client.post("/convert", json={
        "category": "length", "from": "km", "to": "parsec", "value": 1})
    print(f"\nUnknown unit -> {bad_unit.status_code}: "
          f"{bad_unit.get_json()['error']}")
    bad_kelvin = client.post("/convert", json={
        "category": "temperature", "from": "K", "to": "C", "value": -5})
    print(f"Negative Kelvin -> {bad_kelvin.status_code}: "
          f"{bad_kelvin.get_json()['error']}")


if __name__ == "__main__":
    main()
