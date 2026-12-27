"""Demo: add units, rent a few, print occupancy and monthly revenue."""
try:
    from .storage_unit_api import create_app
except ImportError:
    from storage_unit_api import create_app


def main():
    client = create_app().test_client()
    plan = [("A1", "small"), ("A2", "small"), ("B1", "medium"),
            ("B2", "large"), ("C1", "xl")]
    units = {code: client.post("/units", json={"code": code, "size": size}).get_json()
             for code, size in plan}
    rentals = [("A1", "Ayesha", 3), ("B1", "Bilal", 6), ("C1", "Chen", 1)]
    for code, tenant, months in rentals:
        r = client.post(f"/units/{units[code]['id']}/rent",
                        json={"tenant": tenant, "months": months,
                              "start_date": "2026-12-01"}).get_json()
        print(f"unit {code} ({r['size']}) -> {tenant}, {months} months, "
              f"paid ${r['total_due']:.2f}, through {r['paid_through']}")
    s = client.get("/summary?as_of=2026-12-27").get_json()
    print(f"Occupancy: {s['rented']}/{s['total_units']} "
          f"({s['occupancy_percent']}%)  Monthly revenue: "
          f"${s['monthly_revenue']:.2f}  Collected: ${s['total_collected']:.2f}")


if __name__ == "__main__":
    main()
