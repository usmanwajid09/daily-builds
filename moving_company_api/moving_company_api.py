"""Moving company API.

Bookings are priced from truck size (base fee + per-km + per-m3 of load
volume) plus a fee for crew beyond the included two movers. The fleet is
finite, so each truck size has a per-day capacity; a 25% deposit is due
at booking time.
"""
from datetime import date

from flask import Flask, jsonify, request

TRUCKS = {
    # size: base fee, price per km, price per m3, trucks available per day
    "small": {"base": 200.0, "per_km": 1.5, "per_m3": 8.0, "fleet": 3},
    "medium": {"base": 350.0, "per_km": 2.0, "per_m3": 10.0, "fleet": 2},
    "large": {"base": 550.0, "per_km": 2.8, "per_m3": 12.0, "fleet": 1},
}
INCLUDED_CREW = 2
EXTRA_CREW_FEE = 40.0
DEPOSIT_RATE = 0.25
MAX_CREW = 6


def _err(message, status=400):
    return jsonify({"error": message}), status


def _is_number(value):
    return isinstance(value, (int, float)) and not isinstance(value, bool)


def create_app():
    app = Flask(__name__)
    store = {"bookings": {}, "next_id": 1}

    @app.get("/health")
    def health():
        return jsonify({"status": "ok"})

    @app.get("/trucks")
    def trucks():
        return jsonify({"trucks": TRUCKS, "included_crew": INCLUDED_CREW,
                        "extra_crew_fee": EXTRA_CREW_FEE,
                        "deposit_rate": DEPOSIT_RATE})

    @app.post("/bookings")
    def create_booking():
        data = request.get_json(silent=True) or {}
        customer = data.get("customer")
        size = data.get("truck_size")
        distance = data.get("distance_km")
        volume = data.get("volume_m3")
        crew = data.get("crew_size", INCLUDED_CREW)
        move_date = data.get("date")
        if not isinstance(customer, str) or not customer.strip():
            return _err("customer is required")
        if size not in TRUCKS:
            return _err(f"truck_size must be one of {sorted(TRUCKS)}")
        if not _is_number(distance) or distance <= 0:
            return _err("distance_km must be a positive number")
        if not _is_number(volume) or volume <= 0:
            return _err("volume_m3 must be a positive number")
        if not isinstance(crew, int) or isinstance(crew, bool) \
                or not 1 <= crew <= MAX_CREW:
            return _err(f"crew_size must be an integer 1-{MAX_CREW}")
        try:
            date.fromisoformat(move_date)
        except (TypeError, ValueError):
            return _err("date must be YYYY-MM-DD")
        spec = TRUCKS[size]
        same_day = sum(1 for b in store["bookings"].values()
                       if b["date"] == move_date and b["truck_size"] == size
                       and b["status"] != "cancelled")
        if same_day >= spec["fleet"]:
            return _err(f"no {size} trucks left on {move_date}", 409)
        crew_fee = max(0, crew - INCLUDED_CREW) * EXTRA_CREW_FEE
        price = round(spec["base"] + distance * spec["per_km"]
                      + volume * spec["per_m3"] + crew_fee, 2)
        booking = {
            "id": store["next_id"], "customer": customer.strip(),
            "truck_size": size, "date": move_date,
            "distance_km": distance, "volume_m3": volume, "crew_size": crew,
            "crew_fee": crew_fee, "price": price,
            "deposit_due": round(price * DEPOSIT_RATE, 2),
            "status": "booked",
        }
        store["bookings"][booking["id"]] = booking
        store["next_id"] += 1
        return jsonify(booking), 201

    @app.get("/bookings")
    def list_bookings():
        bookings = list(store["bookings"].values())
        move_date = request.args.get("date")
        if move_date:
            bookings = [b for b in bookings if b["date"] == move_date]
        return jsonify({"bookings": bookings})

    @app.get("/bookings/<int:booking_id>")
    def get_booking(booking_id):
        booking = store["bookings"].get(booking_id)
        if booking is None:
            return _err("booking not found", 404)
        return jsonify(booking)

    @app.get("/availability")
    def availability():
        move_date = request.args.get("date", date.today().isoformat())
        try:
            date.fromisoformat(move_date)
        except ValueError:
            return _err("date must be YYYY-MM-DD")
        result = {}
        for size, spec in TRUCKS.items():
            used = sum(1 for b in store["bookings"].values()
                       if b["date"] == move_date and b["truck_size"] == size
                       and b["status"] != "cancelled")
            result[size] = {"fleet": spec["fleet"], "booked": used,
                            "available": spec["fleet"] - used}
        return jsonify({"date": move_date, "availability": result})

    @app.post("/bookings/<int:booking_id>/complete")
    def complete(booking_id):
        booking = store["bookings"].get(booking_id)
        if booking is None:
            return _err("booking not found", 404)
        if booking["status"] != "booked":
            return _err(f"booking is {booking['status']}, cannot complete", 409)
        booking["status"] = "completed"
        return jsonify(booking)

    @app.post("/bookings/<int:booking_id>/cancel")
    def cancel(booking_id):
        booking = store["bookings"].get(booking_id)
        if booking is None:
            return _err("booking not found", 404)
        if booking["status"] != "booked":
            return _err(f"booking is {booking['status']}, cannot cancel", 409)
        booking["status"] = "cancelled"
        return jsonify(booking)

    @app.get("/summary")
    def summary():
        bookings = list(store["bookings"].values())
        active = [b for b in bookings if b["status"] != "cancelled"]
        completed = [b for b in bookings if b["status"] == "completed"]
        return jsonify({
            "total_bookings": len(bookings),
            "booked": sum(1 for b in bookings if b["status"] == "booked"),
            "completed": len(completed),
            "cancelled": sum(1 for b in bookings if b["status"] == "cancelled"),
            "booked_value": round(sum(b["price"] for b in active), 2),
            "deposits_due": round(sum(b["deposit_due"] for b in active), 2),
            "revenue": round(sum(b["price"] for b in completed), 2),
        })

    return app


if __name__ == "__main__":
    create_app().run(debug=True)
