"""Pool cleaning API.

Visits are priced by pool-size tier plus optional chemical/service
add-ons. Recurring plans earn a discount (weekly 20%, biweekly 10%).
Technicians have a daily visit cap, enforced when a visit is booked
with (or assigned to) a technician.
"""
from datetime import date

from flask import Flask, jsonify, request

POOL_TIERS = {"small": 80.0, "medium": 110.0, "large": 150.0}
ADDONS = {
    "chlorine": 25.0,
    "algaecide": 20.0,
    "filter_clean": 35.0,
    "salt_topup": 30.0,
}
FREQUENCY_DISCOUNTS = {"one_time": 0.0, "biweekly": 0.10, "weekly": 0.20}
DEFAULT_DAILY_CAP = 5


def _err(message, status=400):
    return jsonify({"error": message}), status


def create_app():
    app = Flask(__name__)
    store = {"technicians": {}, "visits": {}, "next_tech": 1, "next_visit": 1}

    def tech_load(tech_id, visit_date):
        return sum(1 for v in store["visits"].values()
                   if v["technician_id"] == tech_id and v["date"] == visit_date
                   and v["status"] in ("booked", "completed"))

    @app.get("/health")
    def health():
        return jsonify({"status": "ok"})

    @app.get("/pricing")
    def pricing():
        return jsonify({"pool_tiers": POOL_TIERS, "addons": ADDONS,
                        "frequency_discounts": FREQUENCY_DISCOUNTS})

    @app.post("/technicians")
    def add_technician():
        data = request.get_json(silent=True) or {}
        name = data.get("name")
        cap = data.get("daily_cap", DEFAULT_DAILY_CAP)
        if not isinstance(name, str) or not name.strip():
            return _err("name is required")
        if not isinstance(cap, int) or isinstance(cap, bool) or cap < 1:
            return _err("daily_cap must be a positive integer")
        tech = {"id": store["next_tech"], "name": name.strip(), "daily_cap": cap}
        store["technicians"][tech["id"]] = tech
        store["next_tech"] += 1
        return jsonify(tech), 201

    @app.get("/technicians")
    def list_technicians():
        return jsonify({"technicians": list(store["technicians"].values())})

    @app.post("/visits")
    def create_visit():
        data = request.get_json(silent=True) or {}
        customer = data.get("customer")
        pool_size = data.get("pool_size")
        addons = data.get("addons", [])
        frequency = data.get("frequency", "one_time")
        visit_date = data.get("date", date.today().isoformat())
        tech_id = data.get("technician_id")
        if not isinstance(customer, str) or not customer.strip():
            return _err("customer is required")
        if pool_size not in POOL_TIERS:
            return _err(f"pool_size must be one of {sorted(POOL_TIERS)}")
        if not isinstance(addons, list) or any(a not in ADDONS for a in addons):
            return _err(f"addons must be a list from {sorted(ADDONS)}")
        if len(set(addons)) != len(addons):
            return _err("addons must not contain duplicates")
        if frequency not in FREQUENCY_DISCOUNTS:
            return _err(f"frequency must be one of {sorted(FREQUENCY_DISCOUNTS)}")
        try:
            date.fromisoformat(visit_date)
        except (TypeError, ValueError):
            return _err("date must be YYYY-MM-DD")
        tech = None
        if tech_id is not None:
            tech = store["technicians"].get(tech_id)
            if tech is None:
                return _err("technician not found", 404)
            if tech_load(tech_id, visit_date) >= tech["daily_cap"]:
                return _err("technician has reached daily cap", 409)
        subtotal = round(POOL_TIERS[pool_size]
                         + sum(ADDONS[a] for a in addons), 2)
        discount = round(subtotal * FREQUENCY_DISCOUNTS[frequency], 2)
        visit = {"id": store["next_visit"], "customer": customer.strip(),
                 "pool_size": pool_size, "addons": list(addons),
                 "frequency": frequency, "date": visit_date,
                 "technician_id": tech_id, "subtotal": subtotal,
                 "discount": discount, "price": round(subtotal - discount, 2),
                 "status": "booked"}
        store["visits"][visit["id"]] = visit
        store["next_visit"] += 1
        return jsonify(visit), 201

    @app.get("/visits")
    def list_visits():
        visits = list(store["visits"].values())
        status = request.args.get("status")
        if status:
            visits = [v for v in visits if v["status"] == status]
        return jsonify({"visits": visits})

    @app.get("/visits/<int:visit_id>")
    def get_visit(visit_id):
        visit = store["visits"].get(visit_id)
        if visit is None:
            return _err("visit not found", 404)
        return jsonify(visit)

    @app.post("/visits/<int:visit_id>/assign")
    def assign(visit_id):
        visit = store["visits"].get(visit_id)
        if visit is None:
            return _err("visit not found", 404)
        data = request.get_json(silent=True) or {}
        tech = store["technicians"].get(data.get("technician_id"))
        if tech is None:
            return _err("technician not found", 404)
        if visit["status"] != "booked":
            return _err(f"visit is {visit['status']}, cannot assign", 409)
        if visit["technician_id"] == tech["id"]:
            return jsonify(visit)
        if tech_load(tech["id"], visit["date"]) >= tech["daily_cap"]:
            return _err("technician has reached daily cap", 409)
        visit["technician_id"] = tech["id"]
        return jsonify(visit)

    @app.post("/visits/<int:visit_id>/complete")
    def complete(visit_id):
        visit = store["visits"].get(visit_id)
        if visit is None:
            return _err("visit not found", 404)
        if visit["status"] != "booked":
            return _err(f"visit is {visit['status']}, cannot complete", 409)
        visit["status"] = "completed"
        return jsonify(visit)

    @app.post("/visits/<int:visit_id>/cancel")
    def cancel(visit_id):
        visit = store["visits"].get(visit_id)
        if visit is None:
            return _err("visit not found", 404)
        if visit["status"] != "booked":
            return _err(f"visit is {visit['status']}, cannot cancel", 409)
        visit["status"] = "cancelled"
        return jsonify(visit)

    @app.get("/summary")
    def summary():
        visits = list(store["visits"].values())
        completed = [v for v in visits if v["status"] == "completed"]
        booked = [v for v in visits if v["status"] == "booked"]
        return jsonify({
            "total_visits": len(visits),
            "booked": len(booked),
            "completed": len(completed),
            "cancelled": sum(1 for v in visits if v["status"] == "cancelled"),
            "recurring_customers": len({v["customer"] for v in visits
                                        if v["frequency"] != "one_time"
                                        and v["status"] != "cancelled"}),
            "booked_value": round(sum(v["price"] for v in booked), 2),
            "revenue": round(sum(v["price"] for v in completed), 2),
            "technicians": len(store["technicians"]),
        })

    return app


if __name__ == "__main__":
    create_app().run(debug=True)
