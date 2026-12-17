import os,sys; sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
from zoo_api.zoo_api import create_app

client = create_app().test_client()
print("enclosure:", client.post("/enclosures", json={"name": "Big Cat House",
      "habitat": "savanna", "capacity_animals": 6}).get_json())
print("animal:", client.post("/animals", json={"name": "Simba", "species": "lion",
      "enclosure_id": 1, "diet": "carnivore", "age_years": 5}).get_json())
print("animal:", client.post("/animals", json={"name": "Nala", "species": "lion",
      "enclosure_id": 1, "diet": "carnivore", "age_years": 4}).get_json())
print("feeding:", client.post("/feedings", json={"animal_id": 1,
      "date": "2026-12-20", "time_hour": 9, "food": "beef", "amount_kg": 7}).get_json())
clash = client.post("/feedings", json={"animal_id": 1, "date": "2026-12-20",
                                       "time_hour": 9, "food": "chicken", "amount_kg": 3})
print("clashing feeding status:", clash.status_code, clash.get_json())
print("complete:", client.post("/feedings/1/complete").get_json())
print("ticket:", client.post("/tickets", json={"visitor": "Usman",
      "date": "2026-12-20", "category": "family", "quantity": 1}).get_json())
print("ticket:", client.post("/tickets", json={"visitor": "Ali",
      "date": "2026-12-20", "category": "child", "quantity": 2}).get_json())
print("enclosure after:", client.get("/enclosures/1").get_json())
print("revenue:", client.get("/revenue").get_json())
