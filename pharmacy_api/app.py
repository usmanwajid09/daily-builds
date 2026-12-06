"""REST pharmacy API built with Flask.

In-memory store, fresh for each app instance (nothing is written to
disk). All responses are JSON. Endpoints:

- ``POST /medicines`` — create a medicine
- ``GET /medicines`` — list all medicines
- ``GET /medicines/<id>`` — fetch one medicine
- ``PATCH /medicines/<id>/stock`` — adjust stock up or down
- ``GET /medicines/low-stock`` — medicines at or below their low-stock
  threshold, each with ``"alert": true``
- ``POST /prescriptions`` — create a prescription (price snapshot per item)
- ``GET /prescriptions`` — list all prescriptions
- ``GET /prescriptions/<id>`` — fetch one prescription
- ``POST /prescriptions/<id>/dispense`` — dispense (decrements stock)
- ``POST /prescriptions/<id>/cancel`` — cancel a pending prescription
"""
from flask import Flask, jsonify, request


def create_app():
    """Return a Flask app with a fresh, empty in-memory pharmacy store."""
    app = Flask(__name__)
    app.config["MEDICINES"] = {}
    app.config["PRESCRIPTIONS"] = {}
    app.config["NEXT_MEDICINE_ID"] = 1
    app.config["NEXT_PRESCRIPTION_ID"] = 1

    def _error(message, status):
        return jsonify({"error": message}), status

    def _is_int(value):
        return isinstance(value, int) and not isinstance(value, bool)

    def _is_number(value):
        return isinstance(value, (int, float)) and not isinstance(value, bool)

    def _get_medicine(medicine_id):
        medicine = app.config["MEDICINES"].get(medicine_id)
        if medicine is None:
            return None, _error(f"medicine {medicine_id} not found", 404)
        return medicine, None

    def _get_prescription(prescription_id):
        prescription = app.config["PRESCRIPTIONS"].get(prescription_id)
        if prescription is None:
            return None, _error(
                f"prescription {prescription_id} not found", 404
            )
        return prescription, None

    def _medicine_view(medicine, alert=False):
        view = {
            "id": medicine["id"],
            "name": medicine["name"],
            "price": medicine["price"],
            "stock": medicine["stock"],
            "low_stock_threshold": medicine["low_stock_threshold"],
        }
        if alert:
            view["alert"] = True
        return view

    def _prescription_view(prescription):
        return {
            "id": prescription["id"],
            "doctor_name": prescription["doctor_name"],
            "patient_name": prescription["patient_name"],
            "items": [
                {
                    "medicine_id": item["medicine_id"],
                    "quantity": item["quantity"],
                    "unit_price": item["unit_price"],
                    "line_total": item["line_total"],
                }
                for item in prescription["items"]
            ],
            "total_cost": prescription["total_cost"],
            "status": prescription["status"],
        }

    # ---- Medicines -------------------------------------------------

    @app.post("/medicines")
    def create_medicine():
        data = request.get_json(silent=True)
        if not isinstance(data, dict):
            return _error("request body must be a JSON object", 400)
        name = data.get("name")
        if not isinstance(name, str) or not name.strip():
            return _error(
                "name is required and must be a non-empty string", 400
            )
        price = data.get("price")
        if not _is_number(price):
            return _error("price is required and must be a number", 400)
        if price <= 0:
            return _error("price must be a positive number", 400)
        stock = data.get("stock")
        if not _is_int(stock):
            return _error("stock is required and must be an integer", 400)
        if stock < 0:
            return _error("stock must be 0 or more", 400)
        threshold = data.get("low_stock_threshold", 5)
        if not _is_int(threshold):
            return _error(
                "low_stock_threshold must be an integer", 400
            )
        if threshold < 0:
            return _error("low_stock_threshold must be 0 or more", 400)
        medicine_id = app.config["NEXT_MEDICINE_ID"]
        app.config["NEXT_MEDICINE_ID"] += 1
        medicine = {
            "id": medicine_id,
            "name": name.strip(),
            "price": price,
            "stock": stock,
            "low_stock_threshold": threshold,
        }
        app.config["MEDICINES"][medicine_id] = medicine
        return jsonify(_medicine_view(medicine)), 201

    @app.get("/medicines")
    def list_medicines():
        medicines = sorted(
            app.config["MEDICINES"].values(), key=lambda m: m["id"]
        )
        return jsonify([_medicine_view(m) for m in medicines])

    @app.get("/medicines/low-stock")
    def list_low_stock():
        low = [
            _medicine_view(m, alert=True)
            for m in sorted(
                app.config["MEDICINES"].values(), key=lambda m: m["id"]
            )
            if m["stock"] <= m["low_stock_threshold"]
        ]
        return jsonify(low)

    @app.get("/medicines/<int:medicine_id>")
    def get_medicine(medicine_id):
        medicine, err = _get_medicine(medicine_id)
        if err is not None:
            return err
        return jsonify(_medicine_view(medicine))

    @app.patch("/medicines/<int:medicine_id>/stock")
    def adjust_stock(medicine_id):
        medicine, err = _get_medicine(medicine_id)
        if err is not None:
            return err
        data = request.get_json(silent=True)
        if not isinstance(data, dict):
            return _error("request body must be a JSON object", 400)
        adjust = data.get("adjust")
        if not _is_int(adjust):
            return _error("adjust is required and must be an integer", 400)
        if medicine["stock"] + adjust < 0:
            return _error(
                f"stock cannot go below 0 "
                f"(current stock {medicine['stock']}, adjust {adjust})",
                400,
            )
        medicine["stock"] += adjust
        return jsonify(_medicine_view(medicine))

    # ---- Prescriptions ---------------------------------------------

    @app.post("/prescriptions")
    def create_prescription():
        data = request.get_json(silent=True)
        if not isinstance(data, dict):
            return _error("request body must be a JSON object", 400)
        doctor = data.get("doctor_name")
        if not isinstance(doctor, str) or not doctor.strip():
            return _error(
                "doctor_name is required and must be a non-empty string", 400
            )
        patient = data.get("patient_name")
        if not isinstance(patient, str) or not patient.strip():
            return _error(
                "patient_name is required and must be a non-empty string", 400
            )
        items = data.get("items")
        if not isinstance(items, list) or not items:
            return _error("items is required and must be a non-empty list", 400)
        snapshot_items = []
        total_cost = 0
        for item in items:
            if not isinstance(item, dict):
                return _error(
                    "each item must be an object with medicine_id and quantity",
                    400,
                )
            medicine_id = item.get("medicine_id")
            if not _is_int(medicine_id):
                return _error(
                    "each item's medicine_id is required and must be an integer",
                    400,
                )
            quantity = item.get("quantity")
            if not _is_int(quantity):
                return _error(
                    "each item's quantity is required and must be an integer",
                    400,
                )
            if quantity <= 0:
                return _error(
                    "each item's quantity must be a positive integer", 400
                )
            medicine, err = _get_medicine(medicine_id)
            if err is not None:
                return err
            line_total = medicine["price"] * quantity
            total_cost += line_total
            snapshot_items.append(
                {
                    "medicine_id": medicine_id,
                    "quantity": quantity,
                    "unit_price": medicine["price"],
                    "line_total": line_total,
                }
            )
        prescription_id = app.config["NEXT_PRESCRIPTION_ID"]
        app.config["NEXT_PRESCRIPTION_ID"] += 1
        prescription = {
            "id": prescription_id,
            "doctor_name": doctor.strip(),
            "patient_name": patient.strip(),
            "items": snapshot_items,
            "total_cost": total_cost,
            "status": "pending",
        }
        app.config["PRESCRIPTIONS"][prescription_id] = prescription
        return jsonify(_prescription_view(prescription)), 201

    @app.get("/prescriptions")
    def list_prescriptions():
        prescriptions = sorted(
            app.config["PRESCRIPTIONS"].values(), key=lambda p: p["id"]
        )
        return jsonify([_prescription_view(p) for p in prescriptions])

    @app.get("/prescriptions/<int:prescription_id>")
    def get_prescription(prescription_id):
        prescription, err = _get_prescription(prescription_id)
        if err is not None:
            return err
        return jsonify(_prescription_view(prescription))

    @app.post("/prescriptions/<int:prescription_id>/dispense")
    def dispense_prescription(prescription_id):
        prescription, err = _get_prescription(prescription_id)
        if err is not None:
            return err
        if prescription["status"] == "dispensed":
            return _error(
                f"prescription {prescription_id} is already dispensed", 409
            )
        if prescription["status"] == "cancelled":
            return _error(
                f"prescription {prescription_id} is cancelled and cannot "
                "be dispensed",
                409,
            )
        for item in prescription["items"]:
            medicine = app.config["MEDICINES"][item["medicine_id"]]
            if medicine["stock"] < item["quantity"]:
                return _error(
                    f"insufficient stock for {medicine['name']} "
                    f"(medicine {medicine['id']}): "
                    f"need {item['quantity']}, have {medicine['stock']}",
                    409,
                )
        for item in prescription["items"]:
            app.config["MEDICINES"][item["medicine_id"]]["stock"] -= item[
                "quantity"
            ]
        prescription["status"] = "dispensed"
        return jsonify(_prescription_view(prescription))

    @app.post("/prescriptions/<int:prescription_id>/cancel")
    def cancel_prescription(prescription_id):
        prescription, err = _get_prescription(prescription_id)
        if err is not None:
            return err
        if prescription["status"] == "dispensed":
            return _error(
                f"prescription {prescription_id} is already dispensed "
                "and cannot be cancelled",
                409,
            )
        if prescription["status"] == "cancelled":
            return _error(
                f"prescription {prescription_id} is already cancelled", 409
            )
        prescription["status"] = "cancelled"
        return jsonify(_prescription_view(prescription))

    @app.errorhandler(404)
    def handle_404(exc):
        return _error("route not found", 404)

    return app
