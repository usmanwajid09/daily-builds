"""Demo: book a few moves and print booked value / deposits."""
try:
    from .moving_company_api import create_app
except ImportError:
    from moving_company_api import create_app


def main():
    client = create_app().test_client()
    moves = [
        {"customer": "Ayesha", "truck_size": "medium", "date": "2026-12-30",
         "distance_km": 25, "volume_m3": 12, "crew_size": 3},
        {"customer": "Bilal", "truck_size": "small", "date": "2026-12-30",
         "distance_km": 8, "volume_m3": 4, "crew_size": 2},
        {"customer": "Chen", "truck_size": "large", "date": "2026-12-31",
         "distance_km": 60, "volume_m3": 30, "crew_size": 5},
    ]
    for payload in moves:
        b = client.post("/bookings", json=payload).get_json()
        print(f"booking {b['id']}: {b['customer']} {b['truck_size']} truck "
              f"{b['distance_km']}km -> ${b['price']:.2f} "
              f"(deposit ${b['deposit_due']:.2f})")
        client.post(f"/bookings/{b['id']}/complete")
    s = client.get("/summary").get_json()
    print(f"Completed: {s['completed']}  Revenue: ${s['revenue']:.2f}  "
          f"Deposits due: ${s['deposits_due']:.2f}")


if __name__ == "__main__":
    main()
