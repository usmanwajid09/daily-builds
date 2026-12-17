import os,sys; sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
from observatory_api.observatory_api import create_app

client = create_app().test_client()
print("telescope:", client.post("/telescopes", json={"name": "Main Reflector",
      "aperture_mm": 400, "mount": "equatorial"}).get_json())
print("slot:", client.post("/slots", json={"telescope_id": 1,
      "date": "2026-12-20", "start_hour": 20, "hours": 2, "capacity": 12,
      "target": "Saturn", "price": 15}).get_json())
clash = client.post("/slots", json={"telescope_id": 1, "date": "2026-12-20",
                                    "start_hour": 21})
print("clashing slot status:", clash.status_code, clash.get_json())
print("reservation:", client.post("/reservations", json={"slot_id": 1,
      "visitor": "Usman", "people": 3}).get_json())
print("slot after:", client.get("/slots/1").get_json())
print("revenue before weather:", client.get("/revenue").get_json())
print("weather-cancel:", client.post("/slots/1/weather-cancel",
      json={"reason": "cloud cover"}).get_json())
print("reservation after:", client.get("/reservations/1").get_json())
print("revenue after weather:", client.get("/revenue").get_json())
