import os,sys; sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
from flower_shop_api.flower_shop_api import create_app

client = create_app().test_client()
print("bouquet:", client.post("/bouquets", json={"name": "Rose Dozen", "flower": "rose", "stems": 12, "price": 45, "stock": 10}).get_json())
print("bouquet:", client.post("/bouquets", json={"name": "Tulip Bunch", "flower": "tulip", "stems": 8, "price": 30, "stock": 5}).get_json())
print("order:", client.post("/orders", json={"bouquet_id": 1, "customer": "Usman", "recipient": "Ayesha", "quantity": 2, "delivery_date": "2026-12-21", "occasion": "anniversary"}).get_json())
print("order:", client.post("/orders", json={"bouquet_id": 2, "customer": "Ali", "quantity": 3, "delivery_date": "2026-12-21", "occasion": "birthday"}).get_json())
oversell = client.post("/orders", json={"bouquet_id": 2, "customer": "Sara", "quantity": 6, "delivery_date": "2026-12-22"})
print("oversell status:", oversell.status_code, oversell.get_json())
print("tulips left:", client.get("/bouquets/2").get_json())
print("revenue:", client.get("/revenue").get_json())
