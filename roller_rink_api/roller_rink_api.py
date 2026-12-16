"""Roller rink API: sessions, skate rentals by size/stock, bookings, revenue."""
import re

from flask import Flask, jsonify, request

DATE_RE = re.compile(r"^\d{4}-\d{2}-\d{2}$")
TICKET_PRICE = 10.00
SKATE_RENTAL_PRICE = 5.00


def _is_int(v):
    return isinstance(v, int) and not isinstance(v, bool)


def create_app():
    app = Flask(__name__)
    sessions, bookings, skate_stock = {}, {}, {}  # size -> pairs owned
    counters = {"session": 0, "booking": 0}

    def err(msg, code):
        return jsonify({"error": msg}), code

    def session_view(session):
        booked = sum(b["tickets"] for b in bookings.values()
                     if b["session_id"] == session["id"]
                     and b["status"] == "confirmed")
        return {**session, "tickets_booked": booked,
                "spots_left": session["capacity"] - booked}

    @app.post("/sessions")
    def create_session():
        data = request.get_json(silent=True) or {}
        date = data.get("date")
        if not isinstance(date, str) or not DATE_RE.match(date):
            return err("date must be YYYY-MM-DD", 400)
        start_hour, hours, capacity = (data.get("start_hour"),
                                       data.get("hours", 2),
                                       data.get("capacity"))
        if not _is_int(start_hour) or not 0 <= start_hour <= 23:
            return err("start_hour must be 0-23", 400)
        if not _is_int(hours) or not 1 <= hours <= 4:
            return err("hours must be 1-4", 400)
        if start_hour + hours > 24:
            return err("session runs past closing (midnight)", 400)
        if not _is_int(capacity) or not 1 <= capacity <= 300:
            return err("capacity must be 1-300", 400)
        end_hour = start_hour + hours
        for s in sessions.values():
            if (s["date"] == date and s["status"] == "scheduled"
                    and start_hour < s["end_hour"] and s["start_hour"] < end_hour):
                return err("a session already runs at that time", 409)
        counters["session"] += 1
        session = {"id": counters["session"], "date": date,
                   "start_hour": start_hour, "end_hour": end_hour,
                   "hours": hours, "capacity": capacity,
                   "theme": data.get("theme", "open skate"),
                   "status": "scheduled"}
        sessions[session["id"]] = session
        return jsonify(session_view(session)), 201

    @app.get("/sessions")
    def list_sessions():
        items = list(sessions.values())
        date = request.args.get("date")
        if date:
            items = [s for s in items if s["date"] == date]
        return jsonify({"sessions": [session_view(s) for s in items]})

    @app.get("/sessions/<int:session_id>")
    def get_session(session_id):
        session = sessions.get(session_id)
        if not session:
            return err("session not found", 404)
        return jsonify(session_view(session))

    @app.post("/sessions/<int:session_id>/cancel")
    def cancel_session(session_id):
        session = sessions.get(session_id)
        if not session:
            return err("session not found", 404)
        if session["status"] == "cancelled":
            return err("session already cancelled", 409)
        session["status"] = "cancelled"
        return jsonify(session_view(session))

    @app.post("/skates")
    def add_skates():
        data = request.get_json(silent=True) or {}
        size, stock = data.get("size"), data.get("stock")
        if not _is_int(size) or not 25 <= size <= 50:
            return err("size must be an EU shoe size 25-50", 400)
        if not _is_int(stock) or stock < 1:
            return err("stock must be a positive integer", 400)
        skate_stock[size] = skate_stock.get(size, 0) + stock
        return jsonify({"size": size, "stock": skate_stock[size]}), 201

    @app.get("/skates")
    def list_skates():
        return jsonify({"skates": [{"size": s, "stock": n}
                                    for s, n in sorted(skate_stock.items())]})

    @app.post("/bookings")
    def create_booking():
        data = request.get_json(silent=True) or {}
        session_id = data.get("session_id")
        if not _is_int(session_id):
            return err("session_id must be an integer", 400)
        session = sessions.get(session_id)
        if not session:
            return err("session not found", 404)
        if session["status"] != "scheduled":
            return err("session is cancelled", 409)
        customer = data.get("customer")
        if not isinstance(customer, str) or not customer.strip():
            return err("customer is required", 400)
        tickets = data.get("tickets")
        if not _is_int(tickets) or tickets < 1:
            return err("tickets must be a positive integer", 400)
        rentals = data.get("skate_rentals", 0)
        if not _is_int(rentals) or not 0 <= rentals <= tickets:
            return err("skate_rentals must be 0..tickets", 400)
        size = data.get("skate_size")
        if rentals > 0:
            if not _is_int(size):
                return err("skate_size is required when renting skates", 400)
            if size not in skate_stock:
                return err("no skates stocked in that size", 404)
            rented = sum(b["skate_rentals"] for b in bookings.values()
                         if b["session_id"] == session_id
                         and b["status"] == "confirmed"
                         and b["skate_size"] == size)
            if rented + rentals > skate_stock[size]:
                return err("not enough skates in that size for this session", 409)
        if session_view(session)["spots_left"] < tickets:
            return err("not enough spots left in this session", 409)
        ticket_cost = round(tickets * TICKET_PRICE, 2)
        rental_cost = round(rentals * SKATE_RENTAL_PRICE, 2)
        counters["booking"] += 1
        booking = {"id": counters["booking"], "session_id": session_id,
                   "customer": customer.strip(), "tickets": tickets,
                   "skate_rentals": rentals,
                   "skate_size": size if rentals > 0 else None,
                   "ticket_cost": ticket_cost, "rental_cost": rental_cost,
                   "total": round(ticket_cost + rental_cost, 2),
                   "status": "confirmed"}
        bookings[booking["id"]] = booking
        return jsonify(booking), 201

    @app.get("/bookings")
    def list_bookings():
        items = list(bookings.values())
        session_id = request.args.get("session_id", type=int)
        if session_id is not None:
            items = [b for b in items if b["session_id"] == session_id]
        return jsonify({"bookings": items})

    @app.get("/bookings/<int:booking_id>")
    def get_booking(booking_id):
        booking = bookings.get(booking_id)
        if not booking:
            return err("booking not found", 404)
        return jsonify(booking)

    @app.post("/bookings/<int:booking_id>/cancel")
    def cancel_booking(booking_id):
        booking = bookings.get(booking_id)
        if not booking:
            return err("booking not found", 404)
        if booking["status"] == "cancelled":
            return err("booking already cancelled", 409)
        booking["status"] = "cancelled"
        return jsonify(booking)

    @app.get("/revenue")
    def revenue():
        active = [b for b in bookings.values() if b["status"] == "confirmed"
                  and sessions[b["session_id"]]["status"] == "scheduled"]
        return jsonify({
            "bookings": len(active),
            "tickets_sold": sum(b["tickets"] for b in active),
            "skates_rented": sum(b["skate_rentals"] for b in active),
            "ticket_revenue": round(sum(b["ticket_cost"] for b in active), 2),
            "rental_revenue": round(sum(b["rental_cost"] for b in active), 2),
            "total_revenue": round(sum(b["total"] for b in active), 2),
        })

    return app


if __name__ == "__main__":
    create_app().run(debug=True)
