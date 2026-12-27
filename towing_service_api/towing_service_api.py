"""Towing service API.

Price = (hook-up fee + per-km rate x distance) scaled by a vehicle
class multiplier, plus a 40% after-hours surcharge (pickups before
06:00 or from 22:00). A tow truck can only run one active job at a
time; assigning a busy truck conflicts.
"""
from flask import Flask, jsonify, request

HOOKUP_FEE = 65.0
PER_KM = 3.5
VEHICLE_MULTIPLIERS = {
    "motorcycle": 0.8,
    "car": 1.0,
    "suv": 1.25,
    "truck": 1.6,
}
AFTER_HOURS_SURCHARGE_RATE = 0.40


def _err(message, status=400):
    return jsonify({"error": message}), status


def _is_number(value):
    return isinstance(value, (int, float)) and not isinstance(value, bool)


def create_app():
    app = Flask(__name__)
    store = {"trucks": {}, "requests": {}, "next_truck": 1, "next_req": 1}

    @app.get("/health")
    def health():
        return jsonify({"status": "ok"})

    @app.get("/rates")
    def rates():
        return jsonify({"hookup_fee": HOOKUP_FEE, "per_km": PER_KM,
                        "vehicle_multipliers": VEHICLE_MULTIPLIERS,
                        "after_hours_surcharge_rate": AFTER_HOURS_SURCHARGE_RATE})

    @app.post("/trucks")
    def add_truck():
        data = request.get_json(silent=True) or {}
        name = data.get("name")
        if not isinstance(name, str) or not name.strip():
            return _err("name is required")
        truck = {"id": store["next_truck"], "name": name.strip()}
        store["trucks"][truck["id"]] = truck
        store["next_truck"] += 1
        return jsonify(truck), 201

    @app.get("/trucks")
    def list_trucks():
        busy = {r["truck_id"] for r in store["requests"].values()
                if r["status"] == "assigned"}
        trucks = [dict(t, available=t["id"] not in busy)
                  for t in store["trucks"].values()]
        return jsonify({"trucks": trucks})

    @app.post("/requests")
    def create_request():
        data = request.get_json(silent=True) or {}
        customer = data.get("customer")
        vehicle = data.get("vehicle_class")
        distance = data.get("distance_km")
        pickup_hour = data.get("pickup_hour")
        after_hours = data.get("after_hours")
        if not isinstance(customer, str) or not customer.strip():
            return _err("customer is required")
        if vehicle not in VEHICLE_MULTIPLIERS:
            return _err(f"vehicle_class must be one of {sorted(VEHICLE_MULTIPLIERS)}")
        if not _is_number(distance) or distance <= 0:
            return _err("distance_km must be a positive number")
        if pickup_hour is not None and (
                not isinstance(pickup_hour, int)
                or isinstance(pickup_hour, bool) or not 0 <= pickup_hour <= 23):
            return _err("pickup_hour must be an integer 0-23")
        if after_hours is not None and not isinstance(after_hours, bool):
            return _err("after_hours must be a boolean")
        if after_hours is None:
            after_hours = pickup_hour is not None and (
                pickup_hour < 6 or pickup_hour >= 22)
        multiplier = VEHICLE_MULTIPLIERS[vehicle]
        subtotal = round((HOOKUP_FEE + PER_KM * distance) * multiplier, 2)
        surcharge = round(subtotal * AFTER_HOURS_SURCHARGE_RATE, 2) \
            if after_hours else 0.0
        req = {"id": store["next_req"], "customer": customer.strip(),
               "vehicle_class": vehicle, "distance_km": distance,
               "pickup_hour": pickup_hour, "after_hours": after_hours,
               "multiplier": multiplier, "subtotal": subtotal,
               "after_hours_surcharge": surcharge,
               "price": round(subtotal + surcharge, 2),
               "status": "pending", "truck_id": None}
        store["requests"][req["id"]] = req
        store["next_req"] += 1
        return jsonify(req), 201

    @app.get("/requests")
    def list_requests():
        reqs = list(store["requests"].values())
        status = request.args.get("status")
        if status:
            reqs = [r for r in reqs if r["status"] == status]
        return jsonify({"requests": reqs})

    @app.get("/requests/<int:req_id>")
    def get_request(req_id):
        req = store["requests"].get(req_id)
        if req is None:
            return _err("request not found", 404)
        return jsonify(req)

    @app.post("/requests/<int:req_id>/assign")
    def assign(req_id):
        req = store["requests"].get(req_id)
        if req is None:
            return _err("request not found", 404)
        data = request.get_json(silent=True) or {}
        truck = store["trucks"].get(data.get("truck_id"))
        if truck is None:
            return _err("truck not found", 404)
        if req["status"] != "pending":
            return _err(f"request is {req['status']}, cannot assign", 409)
        if any(r["truck_id"] == truck["id"] and r["status"] == "assigned"
               for r in store["requests"].values()):
            return _err("truck is busy on another job", 409)
        req["truck_id"] = truck["id"]
        req["status"] = "assigned"
        return jsonify(req)

    @app.post("/requests/<int:req_id>/complete")
    def complete(req_id):
        req = store["requests"].get(req_id)
        if req is None:
            return _err("request not found", 404)
        if req["status"] != "assigned":
            return _err(f"request is {req['status']}, cannot complete", 409)
        req["status"] = "completed"
        return jsonify(req)

    @app.post("/requests/<int:req_id>/cancel")
    def cancel(req_id):
        req = store["requests"].get(req_id)
        if req is None:
            return _err("request not found", 404)
        if req["status"] == "completed":
            return _err("completed request cannot be cancelled", 409)
        req["status"] = "cancelled"
        return jsonify(req)

    @app.get("/summary")
    def summary():
        reqs = list(store["requests"].values())
        completed = [r for r in reqs if r["status"] == "completed"]
        return jsonify({
            "total_requests": len(reqs),
            "pending": sum(1 for r in reqs if r["status"] == "pending"),
            "assigned": sum(1 for r in reqs if r["status"] == "assigned"),
            "completed": len(completed),
            "cancelled": sum(1 for r in reqs if r["status"] == "cancelled"),
            "revenue": round(sum(r["price"] for r in completed), 2),
            "trucks": len(store["trucks"]),
            "trucks_available": sum(
                1 for t in store["trucks"].values()
                if not any(r["truck_id"] == t["id"] and r["status"] == "assigned"
                           for r in reqs)),
        })

    return app


if __name__ == "__main__":
    create_app().run(debug=True)
