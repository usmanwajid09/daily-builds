"""Flask discount-coupon API.

In-memory store, fresh for each app instance (nothing is written to
disk). All responses are JSON. Endpoints:

- ``POST /coupons`` — create a coupon (``{"code": str,
  "discount_type": "percent" | "fixed", "discount_value": number,
  "expires_at": ISO 8601 datetime str?, "usage_limit": int >= 1?}``);
  codes are stored uppercased, duplicate codes return 409; new
  coupons start with ``uses = 0`` and ``active = true``
- ``GET /coupons`` — list coupons
- ``GET /coupons/<code>`` — fetch one coupon (case-insensitive lookup)
- ``POST /coupons/<code>/validate`` — validate against a cart
  (``{"cart_total": number > 0}``); returns ``{"valid": true,
  "discount": amount, "final_total": cart_total - discount}``
- ``POST /coupons/<code>/redeem`` — same validation, but on success
  increments ``uses`` by 1 and also returns ``uses_remaining``
- ``DELETE /coupons/<code>`` — delete a coupon

Validation rules: percent discounts are ``cart_total * value / 100``
rounded to 2dp; fixed discounts are capped at ``cart_total`` so the
final total is never negative; an expired coupon or one whose usage
limit is exhausted returns 409; an unknown code returns 404; missing
or invalid fields return 400.

A coupon is ``{"code": str, "discount_type": str, "discount_value":
number, "expires_at": str | None, "usage_limit": int | None,
"uses": int, "active": bool}``.
"""
from datetime import datetime, timezone

from flask import Flask, jsonify, request

DISCOUNT_TYPES = ("percent", "fixed")


def _parse_expiry(value):
    """Parse an ISO 8601 datetime string; return None if invalid."""
    if isinstance(value, str):
        try:
            parsed = datetime.fromisoformat(value.replace("Z", "+00:00"))
        except ValueError:
            return None
        if parsed.tzinfo is None:
            parsed = parsed.replace(tzinfo=timezone.utc)
        return parsed
    return None


def create_app():
    """Return a Flask app with a fresh, empty in-memory coupon store."""
    app = Flask(__name__)
    app.config["COUPONS"] = {}

    def _error(message, status):
        return jsonify({"error": message}), status

    def _get_coupon(code):
        coupon = app.config["COUPONS"].get(code.upper())
        if coupon is None:
            return None, _error(f"coupon {code.upper()} not found", 404)
        return coupon, None

    def _validate_cart_total(data):
        if not isinstance(data, dict):
            return None, _error("request body must be a JSON object", 400)
        cart_total = data.get("cart_total")
        if (
            isinstance(cart_total, bool)
            or not isinstance(cart_total, (int, float))
            or cart_total <= 0
        ):
            return None, _error("cart_total is required and must be a number > 0", 400)
        return cart_total, None

    def _check_usable(coupon):
        """Return an error response if the coupon cannot be used, else None."""
        expires_at = _parse_expiry(coupon["expires_at"])
        if expires_at is not None and datetime.now(timezone.utc) > expires_at:
            return _error(f"coupon {coupon['code']} has expired", 409)
        if (
            coupon["usage_limit"] is not None
            and coupon["uses"] >= coupon["usage_limit"]
        ):
            return _error(f"coupon {coupon['code']} usage limit exhausted", 409)
        return None

    def _discount_for(coupon, cart_total):
        if coupon["discount_type"] == "percent":
            discount = round(cart_total * coupon["discount_value"] / 100, 2)
        else:
            discount = min(coupon["discount_value"], cart_total)
        discount = round(discount, 2)
        return discount, round(cart_total - discount, 2)

    @app.post("/coupons")
    def create_coupon():
        data = request.get_json(silent=True)
        if not isinstance(data, dict):
            return _error("request body must be a JSON object", 400)
        code = data.get("code")
        if not isinstance(code, str) or not code.strip():
            return _error("code is required and must be a non-empty string", 400)
        code = code.strip().upper()
        if code in app.config["COUPONS"]:
            return _error(f"coupon {code} already exists", 409)
        discount_type = data.get("discount_type")
        if discount_type not in DISCOUNT_TYPES:
            return _error(
                f"discount_type must be one of {', '.join(DISCOUNT_TYPES)}", 400
            )
        discount_value = data.get("discount_value")
        if (
            isinstance(discount_value, bool)
            or not isinstance(discount_value, (int, float))
            or discount_value <= 0
        ):
            return _error("discount_value is required and must be a number > 0", 400)
        if discount_type == "percent" and discount_value > 100:
            return _error("percent discount_value must be <= 100", 400)
        expires_at = data.get("expires_at")
        if expires_at is not None:
            if not isinstance(expires_at, str) or _parse_expiry(expires_at) is None:
                return _error(
                    "expires_at must be an ISO 8601 datetime string", 400
                )
        usage_limit = data.get("usage_limit")
        if usage_limit is not None:
            if (
                isinstance(usage_limit, bool)
                or not isinstance(usage_limit, int)
                or usage_limit < 1
            ):
                return _error("usage_limit must be an integer >= 1", 400)
        coupon = {
            "code": code,
            "discount_type": discount_type,
            "discount_value": discount_value,
            "expires_at": expires_at,
            "usage_limit": usage_limit,
            "uses": 0,
            "active": True,
        }
        app.config["COUPONS"][code] = coupon
        return jsonify(coupon), 201

    @app.get("/coupons")
    def list_coupons():
        return jsonify(sorted(app.config["COUPONS"].values(), key=lambda c: c["code"]))

    @app.get("/coupons/<code>")
    def get_coupon(code):
        coupon, err = _get_coupon(code)
        if err is not None:
            return err
        return jsonify(coupon)

    @app.post("/coupons/<code>/validate")
    def validate_coupon(code):
        coupon, err = _get_coupon(code)
        if err is not None:
            return err
        cart_total, cart_err = _validate_cart_total(request.get_json(silent=True))
        if cart_err is not None:
            return cart_err
        unusable = _check_usable(coupon)
        if unusable is not None:
            return unusable
        discount, final_total = _discount_for(coupon, cart_total)
        return jsonify(
            {
                "code": coupon["code"],
                "valid": True,
                "discount": discount,
                "final_total": final_total,
            }
        )

    @app.post("/coupons/<code>/redeem")
    def redeem_coupon(code):
        coupon, err = _get_coupon(code)
        if err is not None:
            return err
        cart_total, cart_err = _validate_cart_total(request.get_json(silent=True))
        if cart_err is not None:
            return cart_err
        unusable = _check_usable(coupon)
        if unusable is not None:
            return unusable
        discount, final_total = _discount_for(coupon, cart_total)
        coupon["uses"] += 1
        uses_remaining = (
            coupon["usage_limit"] - coupon["uses"]
            if coupon["usage_limit"] is not None
            else None
        )
        return jsonify(
            {
                "code": coupon["code"],
                "valid": True,
                "discount": discount,
                "final_total": final_total,
                "uses": coupon["uses"],
                "uses_remaining": uses_remaining,
            }
        )

    @app.delete("/coupons/<code>")
    def delete_coupon(code):
        coupon, err = _get_coupon(code)
        if err is not None:
            return err
        del app.config["COUPONS"][coupon["code"]]
        return jsonify({"deleted": coupon["code"]})

    @app.errorhandler(404)
    def handle_404(exc):
        return _error("route not found", 404)

    return app
