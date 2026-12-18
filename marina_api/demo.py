import os,sys; sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
from marina_api.marina_api import create_app

client = create_app().test_client()
print("berth:", client.post("/berths", json={"code": "A12", "max_length_m": 12, "price_per_night": 40, "pontoon": "A"}).get_json())
print("berth:", client.post("/berths", json={"code": "B03", "max_length_m": 8, "price_per_night": 25, "pontoon": "B"}).get_json())
print("booking:", client.post("/bookings", json={"berth_id": 1, "boat_name": "Sea Lark", "boat_length_m": 10.5, "owner": "Usman", "check_in": "2026-12-24", "check_out": "2026-12-28"}).get_json())
print("booking:", client.post("/bookings", json={"berth_id": 2, "boat_name": "Puffin", "boat_length_m": 6, "owner": "Ali", "check_in": "2026-12-24", "check_out": "2026-12-26"}).get_json())
toolong = client.post("/bookings", json={"berth_id": 2, "boat_name": "Big Yacht", "boat_length_m": 15, "check_in": "2027-01-05", "check_out": "2027-01-07"})
print("too-long status:", toolong.status_code, toolong.get_json())
over = client.post("/bookings", json={"berth_id": 1, "boat_name": "Wave", "boat_length_m": 9, "check_in": "2026-12-27", "check_out": "2026-12-29"})
print("overlap status:", over.status_code, over.get_json())
print("revenue:", client.get("/revenue").get_json())
