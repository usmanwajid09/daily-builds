"""Demo: add a stall and produce, sell stock, show low-stock list.

Runs against Flask's test client — no server is started.
"""
import os
import sys

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))

from farmers_market_api.app import create_app


def main():
    client = create_app().test_client()
    stall = client.post("/stalls", json={
        "name": "Green Acres", "vendor": "Ali"}).get_json()
    apples = client.post(f"/stalls/{stall['id']}/products", json={
        "name": "Apples", "price": 2.5, "stock": 20}).get_json()
    eggs = client.post(f"/stalls/{stall['id']}/products", json={
        "name": "Eggs", "price": 4.0, "stock": 3}).get_json()
    sale = client.post(f"/products/{apples['id']}/sell",
                       json={"quantity": 6}).get_json()
    print(f"Sold {sale['quantity_sold']} x {sale['name']} for "
          f"{sale['sale_total']}; {sale['stock']} left")
    oversell = client.post(f"/products/{eggs['id']}/sell",
                           json={"quantity": 10})
    print(f"Oversell rejected: {oversell.status_code} "
          f"{oversell.get_json()['error']}")
    low = client.get("/low-stock").get_json()
    print(f"Low stock: {[p['name'] for p in low]}")
    print(f"Summary: {client.get('/summary').get_json()}")


if __name__ == "__main__":
    main()
