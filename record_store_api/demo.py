"""Demo: stock vinyl, search by genre/artist, sell, restock, summarise.

Runs against Flask's test client — no server is started.
"""
import os
import sys

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))

from record_store_api.record_store_api import create_app


def main():
    client = create_app().test_client()
    kind_of_blue = client.post("/records", json={
        "artist": "Miles Davis", "title": "Kind of Blue",
        "genre": "Jazz", "price": 4500, "stock": 5}).get_json()
    client.post("/records", json={"artist": "Nusrat Fateh Ali Khan",
                                  "title": "Mustt Mustt", "genre": "Qawwali",
                                  "price": 3800, "stock": 3})
    client.post("/records", json={"artist": "John Coltrane",
                                  "title": "A Love Supreme", "genre": "Jazz",
                                  "price": 4200, "stock": 2})
    jazz = client.get("/records?genre=jazz").get_json()
    print(f"Jazz titles: {[r['title'] for r in jazz]}")
    print(f"Genres: {client.get('/genres').get_json()}")
    sale = client.post(f"/records/{kind_of_blue['id']}/sell",
                       json={"quantity": 2}).get_json()
    print(f"Sold {sale['sale']['quantity']}x {sale['sale']['title']} "
          f"for {sale['sale']['total']}, {sale['stock_remaining']} left")
    oversell = client.post(f"/records/{kind_of_blue['id']}/sell",
                           json={"quantity": 99})
    print(f"Overselling -> {oversell.status_code}: {oversell.get_json()['error']}")
    restocked = client.post(f"/records/{kind_of_blue['id']}/restock",
                            json={"quantity": 4}).get_json()
    print(f"After restock: {restocked['title']} stock {restocked['stock']}")
    summary = client.get("/sales/summary").get_json()
    print(f"Sales summary: {summary['units_sold']} units, revenue {summary['revenue']}")


if __name__ == "__main__":
    main()
