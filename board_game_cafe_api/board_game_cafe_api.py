"""Board game cafe API: game library, table bookings, checkouts, billing.

In-memory store. Tables are booked for a date and a time slot; overlapping
bookings on the same table clash (409), back-to-back slots are fine.
Games are checked out to a booking while copies last, and a session is
billed per person-hour when the group leaves.
"""
from datetime import date

from flask import Flask, jsonify, request

DEFAULT_RATE = 300  # per person per hour


def _error(message, status):
    return jsonify({"error": message}), status


def _body():
    data = request.get_json(silent=True)
    return data if isinstance(data, dict) else None


def _clean_str(value):
    return value.strip() if isinstance(value, str) and value.strip() else None


def _is_number(value):
    return isinstance(value, (int, float)) and not isinstance(value, bool)


def _is_int(value):
    return isinstance(value, int) and not isinstance(value, bool)


def _parse_time(value):
    """'HH:MM' -> minutes since midnight, or None if invalid."""
    if not isinstance(value, str):
        return None
    parts = value.strip().split(":")
    if len(parts) != 2 or not all(p.isdigit() for p in parts):
        return None
    hours, minutes = int(parts[0]), int(parts[1])
    if not (0 <= hours <= 23 and 0 <= minutes <= 59):
        return None
    return hours * 60 + minutes


def _fmt(minutes):
    return f"{minutes // 60:02d}:{minutes % 60:02d}"


def create_app():
    """Create the Flask app with a fresh in-memory store."""
    app = Flask(__name__)
    games, tables, bookings, checkouts = {}, {}, {}, {}
    counters = {"game": 0, "table": 0, "booking": 0, "checkout": 0}

    def copies_out(game_id):
        return sum(1 for c in checkouts.values()
                   if c["game_id"] == game_id and c["status"] == "checked_out")

    def game_view(game):
        return {**game, "copies_available": game["copies"] - copies_out(game["id"])}

    @app.post("/games")
    def create_game():
        data = _body()
        if data is None:
            return _error("JSON object body required", 400)
        title = _clean_str(data.get("title"))
        min_p, max_p = data.get("min_players"), data.get("max_players")
        copies = data.get("copies", 1)
        if title is None:
            return _error("title must be a non-empty string", 400)
        if not _is_int(min_p) or min_p < 1:
            return _error("min_players must be a positive integer", 400)
        if not _is_int(max_p) or max_p < min_p:
            return _error("max_players must be an integer >= min_players", 400)
        if not _is_int(copies) or copies < 1:
            return _error("copies must be a positive integer", 400)
        if any(g["title"].lower() == title.lower() for g in games.values()):
            return _error(f"{title!r} is already in the library", 409)
        counters["game"] += 1
        game = {"id": counters["game"], "title": title, "min_players": min_p,
                "max_players": max_p, "copies": copies}
        games[game["id"]] = game
        return jsonify(game_view(game)), 201

    @app.get("/games")
    def list_games():
        players = request.args.get("players")
        if players is not None and not players.isdigit():
            return _error("players must be a positive integer", 400)
        result = [game_view(g) for g in games.values()]
        if players is not None:
            n = int(players)
            result = [g for g in result if g["min_players"] <= n <= g["max_players"]]
        return jsonify(result)

    @app.get("/games/<int:game_id>")
    def get_game(game_id):
        game = games.get(game_id)
        return jsonify(game_view(game)) if game else _error("game not found", 404)

    @app.post("/tables")
    def create_table():
        data = _body()
        if data is None:
            return _error("JSON object body required", 400)
        name = _clean_str(data.get("name"))
        seats = data.get("seats")
        if name is None:
            return _error("name must be a non-empty string", 400)
        if not _is_int(seats) or seats < 1:
            return _error("seats must be a positive integer", 400)
        if any(t["name"].lower() == name.lower() for t in tables.values()):
            return _error(f"table {name!r} already exists", 409)
        counters["table"] += 1
        table = {"id": counters["table"], "name": name, "seats": seats}
        tables[table["id"]] = table
        return jsonify(table), 201

    @app.get("/tables")
    def list_tables():
        return jsonify(list(tables.values()))

    @app.post("/bookings")
    def create_booking():
        data = _body()
        if data is None:
            return _error("JSON object body required", 400)
        table_id, customer = data.get("table_id"), _clean_str(data.get("customer_name"))
        party = data.get("party_size")
        if not _is_int(table_id):
            return _error("table_id must be an integer", 400)
        if customer is None:
            return _error("customer_name must be a non-empty string", 400)
        table = tables.get(table_id)
        if table is None:
            return _error("table not found", 404)
        if not _is_int(party) or party < 1:
            return _error("party_size must be a positive integer", 400)
        if party > table["seats"]:
            return _error(f"table seats {table['seats']}, party is {party}", 400)
        day = data.get("date", date.today().isoformat())
        try:
            date.fromisoformat(day)
        except (TypeError, ValueError):
            return _error("date must be YYYY-MM-DD", 400)
        start = _parse_time(data.get("start_time"))
        end = _parse_time(data.get("end_time"))
        if start is None or end is None:
            return _error("start_time and end_time must be HH:MM", 400)
        if end <= start:
            return _error("end_time must be after start_time", 400)
        for other in bookings.values():
            if (other["table_id"] == table_id and other["date"] == day
                    and other["status"] == "booked"
                    and start < other["_end"] and other["_start"] < end):
                return _error(f"table already booked "
                              f"{other['start_time']}-{other['end_time']} that day", 409)
        counters["booking"] += 1
        booking = {"id": counters["booking"], "table_id": table_id,
                   "customer_name": customer, "party_size": party, "date": day,
                   "start_time": _fmt(start), "end_time": _fmt(end),
                   "status": "booked", "bill": None,
                   "_start": start, "_end": end}
        bookings[booking["id"]] = booking
        return jsonify(_public(booking)), 201

    def _public(booking):
        return {k: v for k, v in booking.items() if not k.startswith("_")}

    @app.get("/bookings")
    def list_bookings():
        day, table_id = request.args.get("date"), request.args.get("table_id")
        if table_id is not None and not table_id.isdigit():
            return _error("table_id must be an integer", 400)
        result = list(bookings.values())
        if day:
            result = [b for b in result if b["date"] == day]
        if table_id is not None:
            result = [b for b in result if b["table_id"] == int(table_id)]
        return jsonify([_public(b) for b in result])

    @app.get("/bookings/<int:booking_id>")
    def get_booking(booking_id):
        booking = bookings.get(booking_id)
        return jsonify(_public(booking)) if booking else _error("booking not found", 404)

    @app.post("/bookings/<int:booking_id>/cancel")
    def cancel_booking(booking_id):
        booking = bookings.get(booking_id)
        if booking is None:
            return _error("booking not found", 404)
        if booking["status"] != "booked":
            return _error(f"booking is {booking['status']}, cannot cancel", 409)
        booking["status"] = "cancelled"
        return jsonify(_public(booking))

    @app.post("/checkouts")
    def create_checkout():
        data = _body()
        if data is None:
            return _error("JSON object body required", 400)
        booking_id, game_id = data.get("booking_id"), data.get("game_id")
        if not _is_int(booking_id) or not _is_int(game_id):
            return _error("booking_id and game_id must be integers", 400)
        booking, game = bookings.get(booking_id), games.get(game_id)
        if booking is None:
            return _error("booking not found", 404)
        if game is None:
            return _error("game not found", 404)
        if booking["status"] != "booked":
            return _error(f"booking is {booking['status']}", 409)
        if not game["min_players"] <= booking["party_size"] <= game["max_players"]:
            return _error(f"{game['title']} plays {game['min_players']}-"
                          f"{game['max_players']}, party is {booking['party_size']}", 400)
        for other in checkouts.values():
            if (other["booking_id"] == booking_id and other["game_id"] == game_id
                    and other["status"] == "checked_out"):
                return _error("that game is already checked out to this table", 409)
        if copies_out(game_id) >= game["copies"]:
            return _error(f"all copies of {game['title']} are out", 409)
        counters["checkout"] += 1
        checkout = {"id": counters["checkout"], "booking_id": booking_id,
                    "game_id": game_id, "game_title": game["title"],
                    "status": "checked_out"}
        checkouts[checkout["id"]] = checkout
        return jsonify(checkout), 201

    @app.get("/checkouts")
    def list_checkouts():
        status = request.args.get("status")
        if status is not None and status not in ("checked_out", "returned"):
            return _error("status must be checked_out or returned", 400)
        result = list(checkouts.values())
        if status:
            result = [c for c in result if c["status"] == status]
        return jsonify(result)

    @app.post("/checkouts/<int:checkout_id>/return")
    def return_checkout(checkout_id):
        checkout = checkouts.get(checkout_id)
        if checkout is None:
            return _error("checkout not found", 404)
        if checkout["status"] == "returned":
            return _error("already returned", 409)
        checkout["status"] = "returned"
        return jsonify(checkout)

    @app.post("/bookings/<int:booking_id>/bill")
    def bill_booking(booking_id):
        booking = bookings.get(booking_id)
        if booking is None:
            return _error("booking not found", 404)
        if booking["status"] != "booked":
            return _error(f"booking is {booking['status']}, cannot bill", 409)
        data = _body() if request.data else {}
        if data is None:
            return _error("JSON object body required", 400)
        hours = data.get("hours_played",
                         (booking["_end"] - booking["_start"]) / 60)
        rate = data.get("rate_per_person_hour", DEFAULT_RATE)
        if not _is_number(hours) or hours <= 0:
            return _error("hours_played must be a positive number", 400)
        if not _is_number(rate) or rate <= 0:
            return _error("rate_per_person_hour must be a positive number", 400)
        total = round(booking["party_size"] * hours * rate, 2)
        booking["bill"] = {"party_size": booking["party_size"],
                           "hours_played": hours,
                           "rate_per_person_hour": rate, "total": total}
        booking["status"] = "completed"
        return jsonify({"booking_id": booking_id, **booking["bill"]})

    @app.errorhandler(404)
    def not_found(_err):
        return _error("route not found", 404)

    return app
