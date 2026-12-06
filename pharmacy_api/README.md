# Pharmacy API

A tiny REST pharmacy API built with Flask. Medicines and prescriptions
live in an in-memory store (fresh on every app start — nothing is written
to disk), so it is ideal for learning REST patterns and for testing with
Flask's test client.

## Why

A pharmacy is a classic CRUD-plus-rules problem: validate the inputs,
track stock, flag medicines running low, snapshot prices onto a
prescription, and only dispense when every item is actually in stock.
This app shows the shape of it — JSON in, JSON out, proper status
codes — without a database getting in the way.

## Usage

```bash
pip install flask
python pharmacy_api/demo.py
```

The demo adds Paracetamol (PKR 150, stock 10) and Amoxicillin
(PKR 450, stock 3, threshold 5), shows the low-stock alert for
Amoxicillin, creates a prescription for 2x Paracetamol + 1x Amoxicillin
(total 750), dispenses it, then fails to dispense a second prescription
for 5x Amoxicillin (only 2 left) with a 409.

To run the app for real:

```bash
flask --app "pharmacy_api.app:create_app" run
```

## API

| Method | Route | Description |
| ------ | ----- | ----------- |
| POST | `/medicines` | Create a medicine: `{"name", "price": number > 0, "stock": int >= 0, "low_stock_threshold": int >= 0 (default 5)}` |
| GET | `/medicines` | List all medicines |
| GET | `/medicines/<id>` | Fetch one medicine |
| PATCH | `/medicines/<id>/stock` | Adjust stock: `{"adjust": int}` — positive adds, negative removes; stock must stay >= 0 |
| GET | `/medicines/low-stock` | Medicines with `stock <= low_stock_threshold`, each with `"alert": true` |
| POST | `/prescriptions` | Create a prescription: `{"doctor_name", "patient_name", "items": [{"medicine_id", "quantity": int > 0}]}` — price snapshot per item, `total_cost` summed |
| GET | `/prescriptions` | List all prescriptions |
| GET | `/prescriptions/<id>` | Fetch one prescription |
| POST | `/prescriptions/<id>/dispense` | Dispense a pending prescription (decrements stock, status `"dispensed"`) |
| POST | `/prescriptions/<id>/cancel` | Cancel a pending prescription (status `"cancelled"`) |

A medicine looks like
`{"id": 1, "name": "Paracetamol", "price": 150, "stock": 10, "low_stock_threshold": 5}`.

A prescription looks like
`{"id": 1, "doctor_name": "Dr. Ayesha Khan", "patient_name": "Usman Wajid", "items": [{"medicine_id": 1, "quantity": 2, "unit_price": 150, "line_total": 300}, {"medicine_id": 2, "quantity": 1, "unit_price": 450, "line_total": 450}], "total_cost": 750, "status": "pending"}`.

Validation errors return `400` with `{"error": "..."}`; unknown ids and
routes return `404`; dispensing with insufficient stock, dispensing an
already-dispensed prescription, and cancelling a dispensed prescription
all return `409`.

## Example output

```
Added medicine: {'id': 1, 'low_stock_threshold': 5, 'name': 'Paracetamol', 'price': 150, 'stock': 10}
Added medicine: {'id': 2, 'low_stock_threshold': 5, 'name': 'Amoxicillin', 'price': 450, 'stock': 3}
Low-stock alerts: [{'alert': True, 'id': 2, 'low_stock_threshold': 5, 'name': 'Amoxicillin', 'price': 450, 'stock': 3}]
Created prescription: {'doctor_name': 'Dr. Ayesha Khan', 'id': 1, 'items': [{'line_total': 300, 'medicine_id': 1, 'quantity': 2, 'unit_price': 150}, {'line_total': 450, 'medicine_id': 2, 'quantity': 1, 'unit_price': 450}], 'patient_name': 'Usman Wajid', 'status': 'pending', 'total_cost': 750}
Total cost: 750
Dispensed prescription 1: {'doctor_name': 'Dr. Ayesha Khan', 'id': 1, 'items': [{'line_total': 300, 'medicine_id': 1, 'quantity': 2, 'unit_price': 150}, {'line_total': 450, 'medicine_id': 2, 'quantity': 1, 'unit_price': 450}], 'patient_name': 'Usman Wajid', 'status': 'dispensed', 'total_cost': 750}
Remaining stock: [{'id': 1, 'low_stock_threshold': 5, 'name': 'Paracetamol', 'price': 150, 'stock': 8}, {'id': 2, 'low_stock_threshold': 5, 'name': 'Amoxicillin', 'price': 450, 'stock': 2}]
Created second prescription: {'doctor_name': 'Dr. Ayesha Khan', 'id': 2, 'items': [{'line_total': 2250, 'medicine_id': 2, 'quantity': 5, 'unit_price': 450}], 'patient_name': 'Usman Wajid', 'status': 'pending', 'total_cost': 2250}
Dispensing 5x Amoxicillin -> 409: {'error': 'insufficient stock for Amoxicillin (medicine 2): need 5, have 2'}
```

## Run tests

```bash
python -m pytest tests/test_pharmacy_api.py -v
```
