"""Demo: pistes, a class and a bout, a piste clash, revenue."""

import os
import sys

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))

from fencing_club_api.fencing_club_api import create_app


def main():
    client = create_app().test_client()
    print("gear:", client.post("/gear", json={"weapon": "foil", "quantity": 10}).get_json())
    print("piste:", client.post("/pistes", json={
        "name": "Piste 1", "price_per_hour": 20}).get_json())
    print("piste:", client.post("/pistes", json={
        "name": "Piste 2", "price_per_hour": 20}).get_json())
    print("session:", client.post("/sessions", json={
        "piste_id": 1, "title": "Foil Class", "kind": "class", "weapon": "foil",
        "date": "2026-12-21", "start_hour": 17, "duration_hours": 2,
        "capacity": 12, "price": 25}).get_json())
    print("session:", client.post("/sessions", json={
        "piste_id": 2, "title": "Epee Bout", "kind": "bout", "weapon": "epee",
        "date": "2026-12-21", "start_hour": 17, "duration_hours": 1,
        "price": 15}).get_json())
    print("booking:", client.post("/bookings", json={
        "session_id": 1, "fencer": "Usman", "spots": 2, "gear_rentals": 2}).get_json())
    print("booking:", client.post("/bookings", json={
        "session_id": 2, "fencer": "Ali"}).get_json())
    clash = client.post("/sessions", json={
        "piste_id": 1, "title": "Clash", "kind": "class", "weapon": "sabre",
        "date": "2026-12-21", "start_hour": 18, "duration_hours": 1, "price": 20})
    print("piste clash status:", clash.status_code, clash.get_json())
    print("revenue:", client.get("/revenue").get_json())


if __name__ == "__main__":
    main()
