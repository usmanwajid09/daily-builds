"""Demo: create coupons, validate and redeem them, hit the error cases."""
import os
import sys

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))

from coupon_api.app import create_app


def main():
    client = create_app().test_client()

    welcome = client.post(
        "/coupons",
        json={"code": "welcome10", "discount_type": "percent",
              "discount_value": 10, "usage_limit": 2},
    ).get_json()
    print(f"Created coupon {welcome['code']}: {welcome['discount_value']}% off, "
          f"usage_limit {welcome['usage_limit']}, uses {welcome['uses']}, "
          f"active {welcome['active']}")

    flat = client.post(
        "/coupons",
        json={"code": "FLAT50", "discount_type": "fixed",
              "discount_value": 50, "expires_at": "2099-12-31T23:59:59Z"},
    ).get_json()
    print(f"Created coupon {flat['code']}: ${flat['discount_value']} off, "
          f"expires {flat['expires_at']}")

    dup = client.post(
        "/coupons",
        json={"code": "Welcome10", "discount_type": "percent",
              "discount_value": 5},
    )
    print(f"Duplicate code (different case) rejected: {dup.status_code} "
          f"{dup.get_json()}")

    checked = client.post(
        "/coupons/welcome10/validate", json={"cart_total": 250}
    ).get_json()
    print(f"Validate WELCOME10 on $250 cart: discount ${checked['discount']}, "
          f"final total ${checked['final_total']}")

    capped = client.post(
        "/coupons/FLAT50/validate", json={"cart_total": 30}
    ).get_json()
    print(f"Validate FLAT50 on $30 cart: discount ${capped['discount']} "
          f"(capped at cart total), final total ${capped['final_total']}")

    for i in (1, 2):
        redeemed = client.post(
            "/coupons/WELCOME10/redeem", json={"cart_total": 100}
        ).get_json()
        print(f"Redeem WELCOME10 #{i} on $100 cart: discount "
              f"${redeemed['discount']}, uses {redeemed['uses']}, "
              f"uses_remaining {redeemed['uses_remaining']}")

    exhausted = client.post(
        "/coupons/WELCOME10/redeem", json={"cart_total": 100}
    )
    print(f"Third redeem (limit 2) rejected: {exhausted.status_code} "
          f"{exhausted.get_json()}")

    expired = client.post(
        "/coupons",
        json={"code": "OLD", "discount_type": "percent", "discount_value": 20,
              "expires_at": "2020-01-01T00:00:00Z"},
    ).get_json()
    gone = client.post("/coupons/old/validate", json={"cart_total": 100})
    print(f"Expired coupon {expired['code']} rejected: {gone.status_code} "
          f"{gone.get_json()}")

    unknown = client.post("/coupons/NOPE/validate", json={"cart_total": 100})
    print(f"Unknown code rejected: {unknown.status_code} {unknown.get_json()}")

    bad_cart = client.post("/coupons/FLAT50/validate", json={"cart_total": -5})
    print(f"Bad cart_total rejected: {bad_cart.status_code} "
          f"{bad_cart.get_json()}")

    deleted = client.delete("/coupons/flat50").get_json()
    print(f"Deleted coupon: {deleted}")
    print(f"Coupons left: "
          f"{[c['code'] for c in client.get('/coupons').get_json()]}")


if __name__ == "__main__":
    main()
