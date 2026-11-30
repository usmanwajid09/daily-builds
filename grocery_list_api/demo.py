"""Demo: create a grocery list, add items, check some off, show totals."""
import os
import sys

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))

from grocery_list_api.app import create_app


def main():
    client = create_app().test_client()

    lst = client.post("/lists", json={"name": "Weekly Shop"}).get_json()
    print(f"Created list #{lst['id']}: {lst['name']}")

    items = [
        ("Milk", 2, "dairy", 320),
        ("Bread", 1, "bakery", 180),
        ("Apples", 6, "produce", 90),
        ("Rice 5kg", 1, "pantry", 1450),
    ]
    for name, qty, category, price in items:
        item = client.post(f"/lists/{lst['id']}/items", json={
            "name": name, "quantity": qty, "category": category,
            "price": price}).get_json()
        print(f"Added #{item['id']}: {item['quantity']} x {item['name']} "
              f"({item['category']}) @ Rs {item['price']} each")

    for item_id in (1, 2):
        client.patch(f"/lists/{lst['id']}/items/{item_id}", json={"checked": True})
    print("Checked off: Milk, Bread")

    summary = client.get(f"/lists/{lst['id']}/summary").get_json()
    print(f"Totals: {summary['total_items']} items, "
          f"{summary['checked']} checked, {summary['unchecked']} unchecked")
    print(f"Estimated cost: Rs {summary['estimated_cost']}, "
          f"checked so far: Rs {summary['checked_cost']}")
    for category, counts in sorted(summary["by_category"].items()):
        print(f"  {category}: {counts['checked']}/{counts['items']} checked")


if __name__ == "__main__":
    main()
