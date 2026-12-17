"""Observatory API: telescopes, night viewing slots, reservations, revenue."""
import re

from flask import Flask, jsonify, request

DATE_RE = re.compile(r"^\d{4}-\d{2}-\d{2}$")
DEFAULT_SLOT_PRICE = 15.00
MOUNTS = {"equatorial", "alt-azimuth", "dobsonian"}


def _is_int(v):
    return isinstance(v, int) and not isinstance(v, bool)


def _is_num(v):
    return isinstance(v, (int, float)) and not isinstance(v, bool)


def create_app():
    app = Flask(__name__)
    telescopes, slots, reservations = {}, {}, {}
    counters = {"telescope": 0, "slot": 0, "reservation": 0}

    def err(msg, code):
        return jsonify({"error": msg}), code

    def slot_view(s):
        booked = sum(r["people"] for r in reservations.values()
                     if r["slot_id"] == s["id"] and r["status"] == "confirmed")
        return {**s, "people_booked": booked,
                "spots_left": s["capacity"] - booked}

    @app.post("/telescopes")
    def create_telescope():
        data = request.get_json(silent=True) or {}
        name = data.get("name")
        if not isinstance(name, str) or not name.strip():
            return err("name is required", 400)
        if any(t["name"].lower() == name.strip().lower()
               for t in telescopes.values()):
            return err("a telescope with that name already exists", 409)
        aperture = data.get("aperture_mm")
        if not _is_num(aperture) or aperture <= 0:
            return err("aperture_mm must be positive", 400)
        mount = data.get("mount", "equatorial")
        if mount not in MOUNTS:
            return err("mount must be equatorial, alt-azimuth or dobsonian", 400)
        counters["telescope"] += 1
        telescope = {"id": counters["telescope"], "name": name.strip(),
                     "aperture_mm": aperture, "mount": mount}
        telescopes[telescope["id"]] = telescope
        return jsonify(telescope), 201

    @app.get("/telescopes")
    def list_telescopes():
        return jsonify({"telescopes": list(telescopes.values())})

    @app.get("/telescopes/<int:telescope_id>")
    def get_telescope(telescope_id):
        telescope = telescopes.get(telescope_id)
        if not telescope:
            return err("telescope not found", 404)
        return jsonify(telescope)

    @app.post("/slots")
    def create_slot():
        data = request.get_json(silent=True) or {}
        telescope_id = data.get("telescope_id")
        if not _is_int(telescope_id):
            return err("telescope_id must be an integer", 400)
        if telescope_id not in telescopes:
            return err("telescope not found", 404)
        date = data.get("date")
        if not isinstance(date, str) or not DATE_RE.match(date):
            return err("date must be YYYY-MM-DD", 400)
        start_hour = data.get("start_hour")
        hours = data.get("hours", 1)
        capacity = data.get("capacity", 10)
        price = data.get("price", DEFAULT_SLOT_PRICE)
        if not _is_int(start_hour) or not 0 <= start_hour <= 23:
            return err("start_hour must be 0-23", 400)
        if not _is_int(hours) or not 1 <= hours <= 8:
            return err("hours must be 1-8", 400)
        if start_hour + hours > 24:
            return err("slot runs past midnight", 400)
        if not _is_int(capacity) or not 1 <= capacity <= 100:
            return err("capacity must be 1-100", 400)
        if not _is_num(price) or price < 0:
            return err("price must be non-negative", 400)
        end_hour = start_hour + hours
        for s in slots.values():
            if (s["telescope_id"] == telescope_id and s["date"] == date
                    and s["status"] == "scheduled"
                    and start_hour < s["end_hour"] and s["start_hour"] < end_hour):
                return err("that telescope is already booked at that time", 409)
        counters["slot"] += 1
        slot = {"id": counters["slot"], "telescope_id": telescope_id,
                "date": date, "start_hour": start_hour, "end_hour": end_hour,
                "hours": hours, "capacity": capacity,
                "target": data.get("target", "open sky"),
                "price": round(price, 2), "status": "scheduled",
                "cancel_reason": None}
        slots[slot["id"]] = slot
        return jsonify(slot_view(slot)), 201

    @app.get("/slots")
    def list_slots():
        items = list(slots.values())
        date = request.args.get("date")
        if date:
            items = [s for s in items if s["date"] == date]
        telescope_id = request.args.get("telescope_id", type=int)
        if telescope_id is not None:
            items = [s for s in items if s["telescope_id"] == telescope_id]
        items.sort(key=lambda s: (s["date"], s["start_hour"]))
        return jsonify({"slots": [slot_view(s) for s in items]})

    @app.get("/slots/<int:slot_id>")
    def get_slot(slot_id):
        slot = slots.get(slot_id)
        if not slot:
            return err("slot not found", 404)
        return jsonify(slot_view(slot))

    @app.post("/slots/<int:slot_id>/weather-cancel")
    def weather_cancel_slot(slot_id):
        slot = slots.get(slot_id)
        if not slot:
            return err("slot not found", 404)
        if slot["status"] == "cancelled":
            return err("slot already cancelled", 409)
        reason = (request.get_json(silent=True) or {}).get(
            "reason", "poor weather")
        if not isinstance(reason, str) or not reason.strip():
            return err("reason must be a non-empty string", 400)
        slot["status"] = "cancelled"
        slot["cancel_reason"] = reason.strip()
        for r in reservations.values():
            if r["slot_id"] == slot_id and r["status"] == "confirmed":
                r["status"] = "cancelled"
        return jsonify(slot_view(slot))

    @app.post("/reservations")
    def create_reservation():
        data = request.get_json(silent=True) or {}
        slot_id = data.get("slot_id")
        if not _is_int(slot_id):
            return err("slot_id must be an integer", 400)
        slot = slots.get(slot_id)
        if not slot:
            return err("slot not found", 404)
        if slot["status"] != "scheduled":
            return err("slot is cancelled", 409)
        visitor = data.get("visitor")
        if not isinstance(visitor, str) or not visitor.strip():
            return err("visitor is required", 400)
        people = data.get("people", 1)
        if not _is_int(people) or people < 1:
            return err("people must be a positive integer", 400)
        if any(r["slot_id"] == slot_id and r["status"] == "confirmed"
               and r["visitor"].lower() == visitor.strip().lower()
               for r in reservations.values()):
            return err("that visitor already has a reservation for this slot", 409)
        if people > slot_view(slot)["spots_left"]:
            return err("not enough spots left in this slot", 409)
        counters["reservation"] += 1
        reservation = {"id": counters["reservation"], "slot_id": slot_id,
                       "visitor": visitor.strip(), "people": people,
                       "unit_price": slot["price"],
                       "total": round(slot["price"] * people, 2),
                       "status": "confirmed"}
        reservations[reservation["id"]] = reservation
        return jsonify(reservation), 201

    @app.get("/reservations")
    def list_reservations():
        items = list(reservations.values())
        slot_id = request.args.get("slot_id", type=int)
        if slot_id is not None:
            items = [r for r in items if r["slot_id"] == slot_id]
        return jsonify({"reservations": items})

    @app.get("/reservations/<int:reservation_id>")
    def get_reservation(reservation_id):
        reservation = reservations.get(reservation_id)
        if not reservation:
            return err("reservation not found", 404)
        return jsonify(reservation)

    @app.post("/reservations/<int:reservation_id>/cancel")
    def cancel_reservation(reservation_id):
        reservation = reservations.get(reservation_id)
        if not reservation:
            return err("reservation not found", 404)
        if reservation["status"] == "cancelled":
            return err("reservation already cancelled", 409)
        reservation["status"] = "cancelled"
        return jsonify(reservation)

    @app.get("/revenue")
    def revenue():
        confirmed = [r for r in reservations.values()
                     if r["status"] == "confirmed"]
        return jsonify({"total_revenue": round(sum(r["total"] for r in confirmed), 2),
                        "people_booked": sum(r["people"] for r in confirmed),
                        "reservations": len(confirmed)})

    return app
