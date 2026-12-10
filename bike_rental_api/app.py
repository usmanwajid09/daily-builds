"""Bike rental API (Flask, in-memory): bikes and rentals.

Endpoints: POST/GET /bikes (?status=), GET /bikes/available,
GET /bikes/<id>, POST/GET /rentals (?status=), GET /rentals/<id>,
POST /rentals/<id>/return, GET /summary. Renting a bike that is
already out is rejected with 409; the return charge is the hourly
rate times the hours used, rounded up to whole hours.
"""
import math

from flask import Flask, jsonify, request

BIKE_TYPES = ("city", "mountain", "electric", "road")


def rental_charge(hourly_rate, hours):
    """Charge for a rental: whole hours (rounded up) x hourly rate."""
    return round(math.ceil(hours) * hourly_rate, 2)


def _is_int(value):
    return isinstance(value, int) and not isinstance(value, bool)


def _is_number(value):
    return isinstance(value, (int, float)) and not isinstance(value, bool)


def create_app():
    app = Flask(__name__)
    app.config.update(BIKES={}, RENTALS={}, NEXT_BIKE_ID=1, NEXT_RENTAL_ID=1)

    def err(msg, status):
        return jsonify({"error": msg}), status

    def body():
        data = request.get_json(silent=True)
        return data if isinstance(data, dict) else None

    def get_bike(bid):
        item = app.config["BIKES"].get(bid)
        return (item, None) if item else (None, err(f"bike {bid} not found", 404))

    def get_rental(rid):
        item = app.config["RENTALS"].get(rid)
        return (item, None) if item else (None, err(f"rental {rid} not found", 404))

    @app.post("/bikes")
    def create_bike():
        data = body()
        if data is None:
            return err("request body must be a JSON object", 400)
        name = data.get("name")
        if not isinstance(name, str) or not name.strip():
            return err("name is required and must be a non-empty string", 400)
        bike_type = data.get("type", "city")
        if bike_type not in BIKE_TYPES:
            return err(f"type must be one of {list(BIKE_TYPES)}", 400)
        rate = data.get("hourly_rate")
        if not _is_number(rate) or rate <= 0:
            return err("hourly_rate is required and must be a positive number", 400)
        name = name.strip()
        if any(b["name"].lower() == name.lower()
               for b in app.config["BIKES"].values()):
            return err(f"bike '{name}' already exists", 409)
        bid = app.config["NEXT_BIKE_ID"]
        app.config["NEXT_BIKE_ID"] += 1
        bike = {"id": bid, "name": name, "type": bike_type,
                "hourly_rate": round(float(rate), 2), "status": "available"}
        app.config["BIKES"][bid] = bike
        return jsonify(dict(bike)), 201

    @app.get("/bikes")
    def list_bikes():
        items = sorted(app.config["BIKES"].values(), key=lambda b: b["id"])
        status = request.args.get("status")
        if status is not None:
            if status not in ("available", "rented"):
                return err("status must be available or rented", 400)
            items = [b for b in items if b["status"] == status]
        return jsonify([dict(b) for b in items])

    @app.get("/bikes/available")
    def list_available():
        return jsonify([dict(b) for b in sorted(
            app.config["BIKES"].values(), key=lambda b: b["id"])
            if b["status"] == "available"])

    @app.get("/bikes/<int:bike_id>")
    def fetch_bike(bike_id):
        bike, failure = get_bike(bike_id)
        return failure or jsonify(dict(bike))

    @app.post("/rentals")
    def create_rental():
        data = body()
        if data is None:
            return err("request body must be a JSON object", 400)
        customer = data.get("customer_name")
        if not isinstance(customer, str) or not customer.strip():
            return err("customer_name is required and must be a "
                       "non-empty string", 400)
        bike_id = data.get("bike_id")
        if not _is_int(bike_id):
            return err("bike_id is required and must be an integer", 400)
        bike, failure = get_bike(bike_id)
        if failure:
            return failure
        if bike["status"] != "available":
            return err(f"bike '{bike['name']}' is not available", 409)
        rid = app.config["NEXT_RENTAL_ID"]
        app.config["NEXT_RENTAL_ID"] += 1
        rental = {"id": rid, "bike_id": bike_id,
                  "customer_name": customer.strip(), "status": "active",
                  "hours": None, "charge": None}
        app.config["RENTALS"][rid] = rental
        bike["status"] = "rented"
        return jsonify(dict(rental)), 201

    @app.get("/rentals")
    def list_rentals():
        items = sorted(app.config["RENTALS"].values(), key=lambda r: r["id"])
        status = request.args.get("status")
        if status is not None:
            if status not in ("active", "returned"):
                return err("status must be active or returned", 400)
            items = [r for r in items if r["status"] == status]
        return jsonify([dict(r) for r in items])

    @app.get("/rentals/<int:rental_id>")
    def fetch_rental(rental_id):
        rental, failure = get_rental(rental_id)
        return failure or jsonify(dict(rental))

    @app.post("/rentals/<int:rental_id>/return")
    def return_rental(rental_id):
        rental, failure = get_rental(rental_id)
        if failure:
            return failure
        if rental["status"] != "active":
            return err("rental has already been returned", 409)
        data = body()
        hours = data.get("hours") if data else None
        if not _is_number(hours) or not 0 < hours <= 24 * 30:
            return err("hours is required and must be a number "
                       "between 0 and 720", 400)
        bike, _ = get_bike(rental["bike_id"])
        rental["hours"] = hours
        rental["charge"] = rental_charge(bike["hourly_rate"], hours)
        rental["status"] = "returned"
        bike["status"] = "available"
        return jsonify(dict(rental))

    @app.get("/summary")
    def summary():
        bikes = list(app.config["BIKES"].values())
        rentals = list(app.config["RENTALS"].values())
        return jsonify({
            "bikes_total": len(bikes),
            "bikes_available": sum(1 for b in bikes
                                   if b["status"] == "available"),
            "active_rentals": sum(1 for r in rentals
                                  if r["status"] == "active"),
            "completed_rentals": sum(1 for r in rentals
                                     if r["status"] == "returned"),
            "revenue": round(sum(r["charge"] or 0 for r in rentals), 2),
        })

    return app
