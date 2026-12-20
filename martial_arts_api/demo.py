"""Demo: schedule classes, book students, print revenue."""

import os
import sys

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))

from martial_arts_api.martial_arts_api import create_app

def main():
    client = create_app().test_client()
    print("class:", client.post("/classes", json={
        "title": "Karate Fundamentals", "instructor": "Sensei Akira",
        "discipline": "karate", "date": "2026-12-21", "start_hour": 17,
        "duration_hours": 2, "capacity": 20, "price": 25}).get_json())
    print("class:", client.post("/classes", json={
        "title": "BJJ Advanced", "instructor": "Coach Maria",
        "discipline": "bjj", "date": "2026-12-21", "start_hour": 19,
        "duration_hours": 2, "capacity": 12, "price": 40,
        "min_belt": "blue"}).get_json())
    print("booking:", client.post("/bookings", json={
        "class_id": 1, "student": "Usman", "spots": 2, "belt": "yellow"}).get_json())
    print("booking:", client.post("/bookings", json={
        "class_id": 2, "student": "Ali", "belt": "brown"}).get_json())
    clash = client.post("/classes", json={
        "title": "Clash", "instructor": "Omar", "discipline": "judo",
        "date": "2026-12-21", "start_hour": 18, "duration_hours": 1,
        "capacity": 10, "price": 20})
    print("mat clash status:", clash.status_code, clash.get_json())
    under = client.post("/bookings", json={
        "class_id": 2, "student": "Bilal", "belt": "white"})
    print("under-belt status:", under.status_code, under.get_json())
    print("class after:", client.get("/classes/1").get_json())
    print("revenue:", client.get("/revenue").get_json())

if __name__ == "__main__":
    main()
