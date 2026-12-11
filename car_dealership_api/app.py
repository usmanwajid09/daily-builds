"""Car Dealership API (Flask, in-memory): stock, test drives, sales.

Cars are added to inventory, customers book test drives in named
slots (one active booking per car per slot), and a car can be sold
once — selling cancels its remaining test drives. Revenue totals
the agreed sale prices.

Endpoints: POST/GET /cars (?status=&make=), GET /cars/<id>,
POST /cars/<id>/test-drives, GET /test-drives (?car_id=&status=),
POST /test-drives/<id>/cancel, POST /cars/<id>/sell, GET /revenue.
"""
from flask import Flask, jsonify, request

CAR_STATUSES = ("available", "sold")
BOOKING_STATUSES = ("booked", "cancelled")


def _is_number(value):
    return isinstance(value, (int, float)) and not isinstance(value, bool)


def create_app():
    app = Flask(__name__)
    app.config.update(CARS={}, NEXT_CAR_ID=1, BOOKINGS={}, NEXT_BOOKING_ID=1)

    def err(msg, status):
        return jsonify({"error": msg}), status

    def body():
        data = request.get_json(silent=True)
        return data if isinstance(data, dict) else None

    def get_car(cid):
        item = app.config["CARS"].get(cid)
        return (item, None) if item else (None, err(f"car {cid} not found", 404))

    @app.post("/cars")
    def add_car():
        data = body()
        if data is None:
            return err("request body must be a JSON object", 400)
        for field in ("make", "model"):
            if not isinstance(data.get(field), str) or not data[field].strip():
                return err(f"{field} is required and must be a "
                           "non-empty string", 400)
        year = data.get("year")
        if (not isinstance(year, int) or isinstance(year, bool)
                or not 1900 <= year <= 2100):
            return err("year is required and must be an integer "
                       "between 1900 and 2100", 400)
        price = data.get("price")
        if not _is_number(price) or price <= 0:
            return err("price is required and must be a positive number", 400)
        mileage = data.get("mileage", 0)
        if not _is_number(mileage) or mileage < 0:
            return err("mileage must be a non-negative number", 400)
        cid = app.config["NEXT_CAR_ID"]
        app.config["NEXT_CAR_ID"] += 1
        car = {"id": cid, "make": data["make"].strip(),
               "model": data["model"].strip(), "year": year,
               "price": round(float(price), 2), "mileage": mileage,
               "status": "available", "buyer": None, "sale_price": None}
        app.config["CARS"][cid] = car
        return jsonify(dict(car)), 201

    @app.get("/cars")
    def list_cars():
        items = sorted(app.config["CARS"].values(), key=lambda c: c["id"])
        status = request.args.get("status")
        if status is not None:
            if status not in CAR_STATUSES:
                return err(f"status must be one of {list(CAR_STATUSES)}", 400)
            items = [c for c in items if c["status"] == status]
        make = request.args.get("make")
        if make is not None:
            items = [c for c in items if c["make"].lower() == make.lower()]
        return jsonify([dict(c) for c in items])

    @app.get("/cars/<int:car_id>")
    def fetch_car(car_id):
        car, failure = get_car(car_id)
        return failure or jsonify(dict(car))

    @app.post("/cars/<int:car_id>/test-drives")
    def book_test_drive(car_id):
        car, failure = get_car(car_id)
        if failure:
            return failure
        data = body()
        if data is None:
            return err("request body must be a JSON object", 400)
        for field in ("customer", "slot"):
            if not isinstance(data.get(field), str) or not data[field].strip():
                return err(f"{field} is required and must be a "
                           "non-empty string", 400)
        if car["status"] == "sold":
            return err("this car has been sold and cannot be test-driven", 409)
        slot = data["slot"].strip()
        if any(b["car_id"] == car_id and b["slot"] == slot
               and b["status"] == "booked"
               for b in app.config["BOOKINGS"].values()):
            return err(f"slot '{slot}' is already booked for this car", 409)
        bid = app.config["NEXT_BOOKING_ID"]
        app.config["NEXT_BOOKING_ID"] += 1
        booking = {"id": bid, "car_id": car_id,
                   "customer": data["customer"].strip(), "slot": slot,
                   "status": "booked"}
        app.config["BOOKINGS"][bid] = booking
        return jsonify(dict(booking)), 201

    @app.get("/test-drives")
    def list_test_drives():
        items = sorted(app.config["BOOKINGS"].values(), key=lambda b: b["id"])
        car_id = request.args.get("car_id")
        if car_id is not None:
            if not car_id.isdigit():
                return err("car_id must be an integer", 400)
            items = [b for b in items if b["car_id"] == int(car_id)]
        status = request.args.get("status")
        if status is not None:
            if status not in BOOKING_STATUSES:
                return err(f"status must be one of {list(BOOKING_STATUSES)}", 400)
            items = [b for b in items if b["status"] == status]
        return jsonify([dict(b) for b in items])

    @app.post("/test-drives/<int:booking_id>/cancel")
    def cancel_test_drive(booking_id):
        booking = app.config["BOOKINGS"].get(booking_id)
        if booking is None:
            return err(f"test drive {booking_id} not found", 404)
        if booking["status"] == "cancelled":
            return err("test drive has already been cancelled", 409)
        booking["status"] = "cancelled"
        return jsonify(dict(booking))

    @app.post("/cars/<int:car_id>/sell")
    def sell_car(car_id):
        car, failure = get_car(car_id)
        if failure:
            return failure
        data = body()
        if data is None:
            return err("request body must be a JSON object", 400)
        if not isinstance(data.get("buyer"), str) or not data["buyer"].strip():
            return err("buyer is required and must be a non-empty string", 400)
        sale_price = data.get("sale_price", car["price"])
        if not _is_number(sale_price) or sale_price <= 0:
            return err("sale_price must be a positive number", 400)
        if car["status"] == "sold":
            return err("this car has already been sold", 409)
        car["status"] = "sold"
        car["buyer"] = data["buyer"].strip()
        car["sale_price"] = round(float(sale_price), 2)
        cancelled = 0
        for booking in app.config["BOOKINGS"].values():
            if booking["car_id"] == car_id and booking["status"] == "booked":
                booking["status"] = "cancelled"
                cancelled += 1
        return jsonify({**car, "test_drives_cancelled": cancelled})

    @app.get("/revenue")
    def revenue():
        cars = list(app.config["CARS"].values())
        sold = [c for c in cars if c["status"] == "sold"]
        return jsonify({
            "cars_in_stock": sum(1 for c in cars if c["status"] == "available"),
            "cars_sold": len(sold),
            "revenue": round(sum(c["sale_price"] for c in sold), 2),
        })

    return app
