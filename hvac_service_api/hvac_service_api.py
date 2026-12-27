"""HVAC service booking API.

In-memory store, fresh on every app start. Price = (service base +
system surcharge) per unit, times the number of units; annual-contract
customers get 20% off. One crew means one active appointment per
date+time slot. Revenue counts completed appointments only.
"""
import re
from datetime import date
from flask import Flask, jsonify, request
_DATE = re.compile(r"^\d{4}-\d{2}-\d{2}$")
_TIME = re.compile(r"^([01]\d|2[0-3]):[0-5]\d$")
def _err(message, status=400):
    return jsonify({"error": message}), status
def _body():
    data = request.get_json(silent=True)
    return data if isinstance(data, dict) else None
def _is_int(v):
    return isinstance(v, int) and not isinstance(v, bool)
def _valid_date(v):
    if not isinstance(v, str) or not _DATE.match(v):
        return False
    try:
        date.fromisoformat(v)
    except ValueError:
        return False
    return True

BASE_PRICES = {"maintenance": 6000, "repair": 9000, "installation": 40000,
               "duct_cleaning": 12000, "refrigerant_refill": 8000}
SYSTEM_SURCHARGE = {"split_ac": 0, "central": 3000, "furnace": 2000, "heat_pump": 2500}
CONTRACT_DISCOUNT = 0.20

def price_for(service, system_type, units, contract=False):
    price = (BASE_PRICES[service] + SYSTEM_SURCHARGE[system_type]) * units
    if contract:
        price = round(price * (1 - CONTRACT_DISCOUNT), 2)
    return price

def create_app():
    app = Flask(__name__)
    appointments = {}
    counter = {"appointment": 0}

    def slot_taken(day, time):
        return any(a["date"] == day and a["time"] == time
                   and a["status"] == "booked" for a in appointments.values())

    @app.get("/prices")
    def prices():
        return jsonify({"base_prices": BASE_PRICES,
                        "system_surcharge": SYSTEM_SURCHARGE,
                        "contract_discount": CONTRACT_DISCOUNT})

    @app.post("/appointments")
    def create_appointment():
        data = _body()
        if data is None:
            return _err("JSON body required")
        customer = data.get("customer")
        if not isinstance(customer, str) or not customer.strip():
            return _err("customer must be a non-empty string")
        service = data.get("service")
        if service not in BASE_PRICES:
            return _err(f"service must be one of {sorted(BASE_PRICES)}")
        system_type = data.get("system_type", "split_ac")
        if system_type not in SYSTEM_SURCHARGE:
            return _err(f"system_type must be one of {sorted(SYSTEM_SURCHARGE)}")
        if not _valid_date(data.get("date")):
            return _err("date must be a valid YYYY-MM-DD date")
        if not isinstance(data.get("time"), str) or not _TIME.match(data["time"]):
            return _err("time must be HH:MM (24-hour)")
        units = data.get("units", 1)
        if not _is_int(units) or not 1 <= units <= 20:
            return _err("units must be an integer between 1 and 20")
        contract = data.get("contract", False)
        if not isinstance(contract, bool):
            return _err("contract must be a boolean")
        if slot_taken(data["date"], data["time"]):
            return _err("that date and time slot is already booked", 409)
        counter["appointment"] += 1
        appt = {"id": counter["appointment"], "customer": customer.strip(),
                "service": service, "system_type": system_type,
                "date": data["date"], "time": data["time"], "units": units,
                "contract": contract,
                "price": price_for(service, system_type, units, contract),
                "status": "booked"}
        appointments[appt["id"]] = appt
        return jsonify(appt), 201

    @app.get("/appointments")
    def list_appointments():
        status = request.args.get("status")
        if status is not None and status not in ("booked", "completed", "cancelled"):
            return _err("status must be booked, completed or cancelled")
        items = [a for a in appointments.values()
                 if status is None or a["status"] == status]
        return jsonify({"appointments": sorted(items, key=lambda a: a["id"])})

    @app.get("/appointments/<int:appt_id>")
    def get_appointment(appt_id):
        appt = appointments.get(appt_id)
        if appt is None:
            return _err("appointment not found", 404)
        return jsonify(appt)

    def _transition(appt_id, target):
        appt = appointments.get(appt_id)
        if appt is None:
            return _err("appointment not found", 404)
        if appt["status"] != "booked":
            return _err(f"cannot mark a {appt['status']} appointment as {target}", 409)
        appt["status"] = target
        return jsonify(appt)

    @app.post("/appointments/<int:appt_id>/complete")
    def complete_appointment(appt_id):
        return _transition(appt_id, "completed")

    @app.post("/appointments/<int:appt_id>/cancel")
    def cancel_appointment(appt_id):
        return _transition(appt_id, "cancelled")

    @app.get("/revenue")
    def revenue():
        done = [a for a in appointments.values() if a["status"] == "completed"]
        return jsonify({"total_revenue": sum(a["price"] for a in done),
                        "completed_appointments": len(done)})

    @app.get("/summary")
    def summary():
        by_service = {}
        for a in appointments.values():
            if a["status"] == "completed":
                by_service[a["service"]] = by_service.get(a["service"], 0) + a["price"]
        return jsonify({
            "total_appointments": len(appointments),
            "booked": sum(1 for a in appointments.values() if a["status"] == "booked"),
            "completed": sum(1 for a in appointments.values() if a["status"] == "completed"),
            "cancelled": sum(1 for a in appointments.values() if a["status"] == "cancelled"),
            "total_revenue": sum(by_service.values()),
            "revenue_by_service": by_service})

    return app

if __name__ == "__main__":
    create_app().run(debug=True)
