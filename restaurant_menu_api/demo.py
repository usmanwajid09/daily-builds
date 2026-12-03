"""Demo for restaurant_menu_api: builds a menu, filters it, updates and
deletes a dish, and prints the cheapest dish per category. Run from
the repo root:

    python restaurant_menu_api/demo.py
"""
import os
import sys

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))

from restaurant_menu_api.app import create_app


def main():
    app = create_app()
    app.config["TESTING"] = True
    client = app.test_client()

    dishes = [
        {"name": "Margherita Pizza", "category": "mains", "price": 850,
         "vegetarian": True},
        {"name": "Chicken Karahi", "category": "mains", "price": 1200,
         "vegetarian": False},
        {"name": "Daal Fry", "category": "mains", "price": 450,
         "vegetarian": True},
        {"name": "Gulab Jamun", "category": "desserts", "price": 300,
         "vegetarian": True},
        {"name": "Kulfi", "category": "desserts", "price": 250,
         "vegetarian": True},
    ]
    added = [client.post("/dishes", json=d).get_json() for d in dishes]
    print(f"Menu has {len(added)} dishes:")
    for dish in added:
        veg = "veg" if dish["vegetarian"] else "non-veg"
        print(f"  - {dish['name']} ({dish['category']}, {veg}): {dish['price']}")

    veg = client.get("/menu", query_string={"vegetarian": "true"}).get_json()
    print(f"\nVegetarian dishes: {len(veg)}")
    mains = client.get("/menu", query_string={"category": "mains"}).get_json()
    print(f"Mains: {len(mains)}")

    specials = client.get("/menu/specials").get_json()
    print("\nCheapest dish per category:")
    for dish in specials:
        print(f"  - {dish['category']}: {dish['name']} at {dish['price']}")

    updated = client.put(f"/dishes/{added[0]['id']}",
                         json={"price": 900}).get_json()
    print(f"\nUpdated {updated['name']} price to {updated['price']}")
    deleted = client.delete(f"/dishes/{added[4]['id']}").get_json()
    print(f"Deleted dish {deleted['deleted']}: {deleted['name']}")
    print(f"Menu now has {len(client.get('/menu').get_json())} dishes")

    bad = client.post("/dishes", json={
        "name": "Free Soup", "category": "starters", "price": 0,
        "vegetarian": True})
    print(f"\nZero price -> {bad.status_code}: {bad.get_json()['error']}")
    missing = client.get("/menu/99")
    print(f"Unknown dish -> {missing.status_code}: "
          f"{missing.get_json()['error']}")


if __name__ == "__main__":
    main()
