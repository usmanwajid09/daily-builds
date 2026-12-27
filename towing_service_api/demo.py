"""Demo: run a few tows (one after-hours) and print revenue."""
try:
    from .towing_service_api import create_app
except ImportError:
    from towing_service_api import create_app


def main():
    client = create_app().test_client()
    truck = client.post("/trucks", json={"name": "Tow-1"}).get_json()
    jobs = [
        {"customer": "Ayesha", "vehicle_class": "car", "distance_km": 12,
         "pickup_hour": 14},
        {"customer": "Bilal", "vehicle_class": "suv", "distance_km": 20,
         "pickup_hour": 23},  # after hours
        {"customer": "Chen", "vehicle_class": "motorcycle", "distance_km": 6,
         "pickup_hour": 10},
    ]
    for payload in jobs:
        req = client.post("/requests", json=payload).get_json()
        client.post(f"/requests/{req['id']}/assign",
                    json={"truck_id": truck["id"]})
        done = client.post(f"/requests/{req['id']}/complete").get_json()
        flag = " (after-hours)" if done["after_hours"] else ""
        print(f"tow {done['id']}: {done['vehicle_class']} "
              f"{done['distance_km']}km{flag} -> ${done['price']:.2f}")
    s = client.get("/summary").get_json()
    print(f"Completed: {s['completed']}  Revenue: ${s['revenue']:.2f}")


if __name__ == "__main__":
    main()
