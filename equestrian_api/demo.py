"""Demo: add horses, book lessons, hit suitability/clash errors."""

import os
import sys

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))

from equestrian_api.equestrian_api import create_app


def main():
    client = create_app().test_client()
    pony = client.post("/horses", json={
        "name": "Biscuit", "breed": "Welsh pony", "age_years": 9,
        "max_rider_weight_kg": 60, "level": "beginner",
        "price_per_hour": 35}).get_json()
    stallion = client.post("/horses", json={
        "name": "Tempest", "breed": "Thoroughbred", "age_years": 7,
        "max_rider_weight_kg": 90, "level": "advanced",
        "price_per_hour": 60}).get_json()
    lesson = client.post("/lessons", json={
        "rider_name": "Ayesha", "rider_weight_kg": 50,
        "rider_level": "beginner", "horse_id": pony["id"],
        "arena": "Indoor", "date": "2026-12-27", "start_time": "10:00",
        "duration_minutes": 90}).get_json()
    print(f"lesson #{lesson['id']}: {lesson['rider_name']} on "
          f"{lesson['horse_name']} in {lesson['arena']} arena, "
          f"{lesson['duration_minutes']} min, price {lesson['price']:.2f}")
    heavy = client.post("/lessons", json={
        "rider_name": "Bilal", "rider_weight_kg": 85,
        "rider_level": "advanced", "horse_id": pony["id"],
        "arena": "Outdoor", "date": "2026-12-27", "start_time": "12:00"})
    print(f"too-heavy rider -> {heavy.status_code}: "
          f"{heavy.get_json()['error']}")
    novice = client.post("/lessons", json={
        "rider_name": "Chen", "rider_weight_kg": 70,
        "rider_level": "beginner", "horse_id": stallion["id"],
        "arena": "Outdoor", "date": "2026-12-27", "start_time": "12:00"})
    print(f"novice on advanced horse -> {novice.status_code}: "
          f"{novice.get_json()['error']}")
    clash = client.post("/lessons", json={
        "rider_name": "Dana", "rider_weight_kg": 55,
        "rider_level": "advanced", "horse_id": stallion["id"],
        "arena": "Indoor", "date": "2026-12-27", "start_time": "10:30"})
    print(f"arena clash -> {clash.status_code}: {clash.get_json()['error']}")
    print("summary:", client.get("/summary").get_json())


if __name__ == "__main__":
    main()
