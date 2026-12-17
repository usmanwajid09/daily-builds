import os,sys; sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
from aquarium_api.aquarium_api import create_app

client = create_app().test_client()
print("tank:", client.post("/tanks", json={"name": "Shark Tunnel", "exhibit": "ocean",
      "species": "blacktip reef shark", "volume_litres": 500000,
      "capacity_fish": 40, "fish_count": 12}).get_json())
print("tank:", client.post("/tanks", json={"name": "Coral Reef", "exhibit": "reef",
      "species": "clownfish", "volume_litres": 20000,
      "capacity_fish": 200, "fish_count": 150}).get_json())
print("add-fish:", client.post("/tanks/1/add-fish", json={"count": 3}).get_json())
slot = client.post("/slots", json={"date": "2026-12-20", "start_hour": 10,
                                   "hours": 2, "capacity": 100})
print("slot:", slot.get_json())
print("ticket:", client.post("/tickets", json={"slot_id": 1, "visitor": "Usman",
      "category": "adult", "quantity": 2}).get_json())
print("ticket:", client.post("/tickets", json={"slot_id": 1, "visitor": "Ali",
      "category": "child", "quantity": 3}).get_json())
over = client.post("/tickets", json={"slot_id": 1, "visitor": "Sara",
                                     "category": "adult", "quantity": 200})
print("oversell status:", over.status_code, over.get_json())
print("slot after:", client.get("/slots/1").get_json())
print("revenue:", client.get("/revenue").get_json())
