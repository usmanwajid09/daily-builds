"""Demo: create services, place an order, advance it to delivered, summary.

Runs against Flask's test client — no server is started.
"""
import os
import sys

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))

from laundry_api.app import create_app


def main():
    client = create_app().test_client()

    wash = client.post(
        "/services", json={"name": "Wash & Fold", "price_per_kg": 250}
    ).get_json()
    print(f"Created service: {wash}")
    dry = client.post(
        "/services", json={"name": "Dry Cleaning", "price_per_kg": 600}
    ).get_json()
    print(f"Created service: {dry}")

    order = client.post(
        "/orders",
        json={
            "customer_name": "Usman Wajid",
            "items": [
                {"service_id": wash["id"], "weight_kg": 4},
                {"service_id": dry["id"], "weight_kg": 1.5},
            ],
        },
    ).get_json()
    print(f"Created order: {order}")
    print(f"Total cost: {order['total_cost']} "
          f"(4 kg x 250 = 1000, 1.5 kg x 600 = 900)")
    print(f"Total weight: {order['total_weight_kg']} kg")
    print(f"Status: {order['status']}")

    for _ in range(3):
        order = client.post(f"/orders/{order['id']}/advance").get_json()
        print(f"Advanced order {order['id']}: status is now {order['status']}")

    done = client.post(f"/orders/{order['id']}/advance")
    print(f"Advancing a delivered order -> {done.status_code}: "
          f"{done.get_json()}")

    summary = client.get("/orders/summary").get_json()
    print(f"Summary: {summary}")


if __name__ == "__main__":
    main()
