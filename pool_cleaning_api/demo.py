"""Demo: book pool-cleaning visits (one weekly plan) and print revenue."""
try:
    from .pool_cleaning_api import create_app
except ImportError:
    from pool_cleaning_api import create_app


def main():
    client = create_app().test_client()
    tech = client.post("/technicians", json={"name": "Sam"}).get_json()
    visits = [
        {"customer": "Ayesha", "pool_size": "medium",
         "addons": ["chlorine"], "frequency": "weekly",
         "date": "2026-12-28", "technician_id": tech["id"]},
        {"customer": "Bilal", "pool_size": "large",
         "addons": ["filter_clean", "algaecide"], "frequency": "one_time",
         "date": "2026-12-28", "technician_id": tech["id"]},
        {"customer": "Chen", "pool_size": "small", "addons": [],
         "frequency": "biweekly", "date": "2026-12-28",
         "technician_id": tech["id"]},
    ]
    for payload in visits:
        v = client.post("/visits", json=payload).get_json()
        client.post(f"/visits/{v['id']}/complete")
        print(f"visit {v['id']}: {v['customer']} {v['pool_size']} pool "
              f"({v['frequency']}) -> ${v['price']:.2f}")
    s = client.get("/summary").get_json()
    print(f"Completed: {s['completed']}  Revenue: ${s['revenue']:.2f}  "
          f"Recurring customers: {s['recurring_customers']}")


if __name__ == "__main__":
    main()
