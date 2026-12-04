"""Flask auction API.

In-memory store, fresh for each app instance (nothing is written to
disk). All responses are JSON. Endpoints:

- ``POST /auctions`` — create an auction (``{"title": str,
  "description": str?, "starting_bid": number, "min_increment":
  number?, "end_time": str}``); new auctions start ``open`` with
  ``current_bid`` equal to ``starting_bid`` and no bids yet
- ``GET /auctions`` — list auctions; ``?status=`` filter
- ``GET /auctions/<id>`` — fetch one auction
- ``POST /auctions/<id>/bids`` — place a bid (``{"bidder": str,
  "amount": number}``); the amount must be at least ``current_bid +
  min_increment``
- ``GET /auctions/<id>/bids`` — list bids in placement order
- ``POST /auctions/<id>/close`` — close an auction; the winner is the
  highest bidder (``null`` if no bids were placed) and ``winning_bid``
  is the current bid

An auction is ``{"id": int, "title": str, "description": str,
"starting_bid": number, "min_increment": number, "end_time": str,
"status": "open" | "closed", "current_bid": number, "winner": str |
None, "winning_bid": number | None}``. A bid is ``{"bidder": str,
"amount": number}``. ``end_time`` must be an ISO 8601 datetime in the
future; a bid on a closed auction, or one whose ``end_time`` has
passed, is rejected with ``409``.
"""
import math
from datetime import datetime, timezone

from flask import Flask, jsonify, request

STATUSES = ("open", "closed")


def _parse_end_time(value):
    """Parse an ISO 8601 datetime string; return an aware datetime or None."""
    if not isinstance(value, str) or not value.strip():
        return None
    text = value.strip()
    if text.endswith(("Z", "z")):
        text = text[:-1] + "+00:00"
    try:
        parsed = datetime.fromisoformat(text)
    except ValueError:
        return None
    if parsed.tzinfo is None:
        parsed = parsed.replace(tzinfo=timezone.utc)
    return parsed


def _is_number(value):
    return (
        isinstance(value, (int, float))
        and not isinstance(value, bool)
        and math.isfinite(value)
    )


def create_app():
    """Return a Flask app with a fresh, empty in-memory auction store."""
    app = Flask(__name__)
    app.config["AUCTIONS"] = {}
    app.config["NEXT_ID"] = 1

    def _error(message, status):
        return jsonify({"error": message}), status

    def _get_auction(auction_id):
        auction = app.config["AUCTIONS"].get(auction_id)
        if auction is None:
            return None, _error(f"auction {auction_id} not found", 404)
        return auction, None

    @app.post("/auctions")
    def create_auction():
        data = request.get_json(silent=True)
        if not isinstance(data, dict):
            return _error("request body must be a JSON object", 400)
        title = data.get("title")
        if not isinstance(title, str) or not title.strip():
            return _error("title is required and must be a non-empty string", 400)
        description = data.get("description", "")
        if not isinstance(description, str):
            return _error("description must be a string", 400)
        starting_bid = data.get("starting_bid")
        if not _is_number(starting_bid) or starting_bid <= 0:
            return _error("starting_bid is required and must be a number > 0", 400)
        min_increment = data.get("min_increment", 1)
        if not _is_number(min_increment) or min_increment <= 0:
            return _error("min_increment must be a number > 0", 400)
        end_time = _parse_end_time(data.get("end_time"))
        if end_time is None:
            return _error(
                "end_time is required and must be an ISO 8601 datetime string", 400
            )
        if end_time <= datetime.now(timezone.utc):
            return _error("end_time must be in the future", 400)
        auction_id = app.config["NEXT_ID"]
        app.config["NEXT_ID"] += 1
        auction = {
            "id": auction_id,
            "title": title.strip(),
            "description": description,
            "starting_bid": starting_bid,
            "min_increment": min_increment,
            "end_time": end_time.isoformat(),
            "status": "open",
            "current_bid": starting_bid,
            "winner": None,
            "winning_bid": None,
            "_bids": [],
        }
        app.config["AUCTIONS"][auction_id] = auction
        return jsonify(_public(auction)), 201

    @app.get("/auctions")
    def list_auctions():
        auctions = sorted(app.config["AUCTIONS"].values(), key=lambda a: a["id"])
        status = request.args.get("status")
        if status is not None:
            if status not in STATUSES:
                return _error(f"status must be one of {', '.join(STATUSES)}", 400)
            auctions = [a for a in auctions if a["status"] == status]
        return jsonify([_public(a) for a in auctions])

    @app.get("/auctions/<int:auction_id>")
    def get_auction(auction_id):
        auction, err = _get_auction(auction_id)
        if err is not None:
            return err
        return jsonify(_public(auction))

    @app.post("/auctions/<int:auction_id>/bids")
    def place_bid(auction_id):
        auction, err = _get_auction(auction_id)
        if err is not None:
            return err
        data = request.get_json(silent=True)
        if not isinstance(data, dict):
            return _error("request body must be a JSON object", 400)
        bidder = data.get("bidder")
        if not isinstance(bidder, str) or not bidder.strip():
            return _error("bidder is required and must be a non-empty string", 400)
        amount = data.get("amount")
        if not _is_number(amount):
            return _error("amount is required and must be a number", 400)
        if auction["status"] == "closed":
            return _error("auction is closed", 409)
        if _parse_end_time(auction["end_time"]) <= datetime.now(timezone.utc):
            return _error("auction has ended", 409)
        minimum = auction["current_bid"] + auction["min_increment"]
        if amount < minimum:
            return _error(
                f"bid must be at least {minimum} "
                f"(current bid {auction['current_bid']} + "
                f"minimum increment {auction['min_increment']})",
                400,
            )
        bid = {"bidder": bidder.strip(), "amount": amount}
        auction["_bids"].append(bid)
        auction["current_bid"] = amount
        return jsonify(bid), 201

    @app.get("/auctions/<int:auction_id>/bids")
    def list_bids(auction_id):
        auction, err = _get_auction(auction_id)
        if err is not None:
            return err
        return jsonify(list(auction["_bids"]))

    @app.post("/auctions/<int:auction_id>/close")
    def close_auction(auction_id):
        auction, err = _get_auction(auction_id)
        if err is not None:
            return err
        if auction["status"] == "closed":
            return _error("auction is already closed", 409)
        auction["status"] = "closed"
        if auction["_bids"]:
            auction["winner"] = auction["_bids"][-1]["bidder"]
        auction["winning_bid"] = auction["current_bid"]
        return jsonify(_public(auction))

    @app.errorhandler(404)
    def handle_404(exc):
        return _error("route not found", 404)

    return app


def _public(auction):
    """Auction dict without the internal bids list."""
    return {k: v for k, v in auction.items() if k != "_bids"}
