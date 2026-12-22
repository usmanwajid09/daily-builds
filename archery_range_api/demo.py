"""Demo: lanes, bookings, a lane clash, revenue."""

import os
import sys

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))

from archery_range_api.archery_range_api import create_app


def main():
    client = create_app().test_client()
    print("bows:", client.post("/bows", json={"draw_weight": 25, "quantity": 4}).get_json())
    print("lane:", client.post("/lanes", json={
        "name": "Lane 1", "price_per_hour": 12, "max_distance_m": 30}).get_json())
    print("lane:", client.post("/lanes", json={
        "name": "Lane 2", "price_per_hour": 18, "max_distance_m": 70}).get_json())
    print("booking:", client.post("/bookings", json={
        "lane_id": 1, "archer": "Usman", "date": "2026-12-21", "start_hour": 10,
        "duration_hours": 2, "experience": "beginner", "instructor": "Coach Sara",
        "bow_draw_weight": 25}).get_json())
    print("booking:", client.post("/bookings", json={
        "lane_id": 2, "archer": "Ali", "date": "2026-12-21", "start_hour": 10,
        "duration_hours": 1, "experience": "advanced"}).get_json())
    clash = client.post("/bookings", json={
        "lane_id": 1, "archer": "Bilal", "date": "2026-12-21", "start_hour": 11,
        "duration_hours": 1, "experience": "advanced"})
    print("lane clash status:", clash.status_code, clash.get_json())
    print("revenue:", client.get("/revenue").get_json())


if __name__ == "__main__":
    main()
