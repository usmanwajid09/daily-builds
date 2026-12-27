"""Demo using Flask test_client (no server needed)."""
from hvac_service_api import create_app

def main():
    client = create_app().test_client()
    print("prices:", client.get("/prices").get_json())
    r = client.post("/appointments", json={
        "customer": "Hotel Pearl", "service": "maintenance",
        "system_type": "central", "units": 4,
        "date": "2027-01-12", "time": "10:00", "contract": True})
    appt = r.get_json()
    print("booked:", r.status_code, appt)
    clash = client.post("/appointments", json={
        "customer": "Dana", "service": "repair",
        "date": "2027-01-12", "time": "10:00"})
    print("slot clash:", clash.status_code, clash.get_json())
    refill = client.post("/appointments", json={
        "customer": "Dana", "service": "refrigerant_refill", "units": 2,
        "date": "2027-01-12", "time": "13:00"}).get_json()
    print("refill:", refill)
    client.post(f"/appointments/{appt['id']}/complete")
    client.post(f"/appointments/{refill['id']}/complete")
    print("revenue:", client.get("/revenue").get_json())
    print("summary:", client.get("/summary").get_json())
    print(f"Headline: revenue {client.get('/revenue').get_json()['total_revenue']} "
          f"from 2 completed appointments (contract central maintenance x4 + refill x2)")

if __name__ == "__main__":
    main()
