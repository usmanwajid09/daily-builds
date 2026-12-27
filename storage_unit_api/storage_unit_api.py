"""Storage unit API.

Units come in priced sizes and are rented for a whole number of months
(10% discount when paying 6+ months upfront). A unit is flagged overdue
once its paid-through date has passed; occupancy and monthly revenue
come from currently rented units.
"""
from datetime import date, timedelta

from flask import Flask, jsonify, request

SIZES = {  # size: monthly price, floor area label
    "small": {"monthly_price": 60.0, "area": "5x5 ft"},
    "medium": {"monthly_price": 110.0, "area": "10x10 ft"},
    "large": {"monthly_price": 180.0, "area": "10x15 ft"},
    "xl": {"monthly_price": 260.0, "area": "10x20 ft"},
}
LONG_TERM_MONTHS = 6
LONG_TERM_DISCOUNT = 0.10
MAX_MONTHS = 24


def _err(message, status=400):
    return jsonify({"error": message}), status


def _public(unit, as_of):
    out = dict(unit)
    out["overdue"] = bool(
        unit["status"] == "rented" and unit["paid_through"]
        and date.fromisoformat(unit["paid_through"]) < as_of)
    return out


def create_app():
    app = Flask(__name__)
    store = {"units": {}, "next_id": 1, "collected": 0.0}

    def parse_as_of():
        raw = request.args.get("as_of")
        if raw is None:
            return date.today(), None
        try:
            return date.fromisoformat(raw), None
        except ValueError:
            return None, _err("as_of must be YYYY-MM-DD")

    @app.get("/health")
    def health():
        return jsonify({"status": "ok"})

    @app.get("/sizes")
    def sizes():
        return jsonify({"sizes": SIZES})

    @app.post("/units")
    def add_unit():
        data = request.get_json(silent=True) or {}
        code, size = data.get("code"), data.get("size")
        if not isinstance(code, str) or not code.strip():
            return _err("code is required")
        if size not in SIZES:
            return _err(f"size must be one of {sorted(SIZES)}")
        if any(u["code"] == code.strip() for u in store["units"].values()):
            return _err("a unit with that code already exists", 409)
        unit = {"id": store["next_id"], "code": code.strip(), "size": size,
                "monthly_price": SIZES[size]["monthly_price"],
                "status": "available", "tenant": None,
                "rented_on": None, "paid_through": None, "months_paid": 0}
        store["units"][unit["id"]] = unit
        store["next_id"] += 1
        return jsonify(_public(unit, date.today())), 201

    @app.get("/units")
    def list_units():
        as_of, error = parse_as_of()
        if error:
            return error
        units = [_public(u, as_of) for u in store["units"].values()]
        status = request.args.get("status")
        if status:
            units = [u for u in units if u["status"] == status]
        if request.args.get("overdue") == "true":
            units = [u for u in units if u["overdue"]]
        return jsonify({"units": units})

    @app.get("/units/<int:unit_id>")
    def get_unit(unit_id):
        unit = store["units"].get(unit_id)
        if unit is None:
            return _err("unit not found", 404)
        as_of, error = parse_as_of()
        if error:
            return error
        return jsonify(_public(unit, as_of))

    @app.post("/units/<int:unit_id>/rent")
    def rent(unit_id):
        unit = store["units"].get(unit_id)
        if unit is None:
            return _err("unit not found", 404)
        data = request.get_json(silent=True) or {}
        tenant = data.get("tenant")
        months = data.get("months", 1)
        start_raw = data.get("start_date", date.today().isoformat())
        if not isinstance(tenant, str) or not tenant.strip():
            return _err("tenant is required")
        if not isinstance(months, int) or isinstance(months, bool) \
                or not 1 <= months <= MAX_MONTHS:
            return _err(f"months must be an integer 1-{MAX_MONTHS}")
        try:
            start = date.fromisoformat(start_raw)
        except (TypeError, ValueError):
            return _err("start_date must be YYYY-MM-DD")
        if unit["status"] == "rented":
            return _err("unit is already rented", 409)
        subtotal = unit["monthly_price"] * months
        discount = round(subtotal * LONG_TERM_DISCOUNT, 2) \
            if months >= LONG_TERM_MONTHS else 0.0
        total = round(subtotal - discount, 2)
        unit.update(status="rented", tenant=tenant.strip(),
                    rented_on=start.isoformat(),
                    paid_through=(start + timedelta(days=30 * months)).isoformat(),
                    months_paid=months)
        store["collected"] = round(store["collected"] + total, 2)
        result = _public(unit, date.today())
        result.update(subtotal=subtotal, discount=discount, total_due=total)
        return jsonify(result)

    @app.post("/units/<int:unit_id>/release")
    def release(unit_id):
        unit = store["units"].get(unit_id)
        if unit is None:
            return _err("unit not found", 404)
        if unit["status"] != "rented":
            return _err("unit is not rented", 409)
        unit.update(status="available", tenant=None, rented_on=None,
                    paid_through=None, months_paid=0)
        return jsonify(_public(unit, date.today()))

    @app.get("/summary")
    def summary():
        as_of, error = parse_as_of()
        if error:
            return error
        units = [_public(u, as_of) for u in store["units"].values()]
        rented = [u for u in units if u["status"] == "rented"]
        return jsonify({
            "total_units": len(units),
            "rented": len(rented),
            "available": len(units) - len(rented),
            "occupancy_percent": round(100 * len(rented) / len(units), 1)
            if units else 0.0,
            "monthly_revenue": round(sum(u["monthly_price"] for u in rented), 2),
            "total_collected": store["collected"],
            "overdue": sum(1 for u in units if u["overdue"]),
        })

    return app


if __name__ == "__main__":
    create_app().run(debug=True)
