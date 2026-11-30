"""Tests for grocery_list_api."""
import os
import sys

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))

import pytest

from grocery_list_api.app import create_app


@pytest.fixture
def client():
    return create_app().test_client()


@pytest.fixture
def grocery_list(client):
    return client.post("/lists", json={"name": "Weekly Shop"}).get_json()


def test_create_and_list_lists(client):
    r = client.post("/lists", json={"name": "Weekly Shop"})
    assert r.status_code == 201
    assert r.get_json()["name"] == "Weekly Shop"
    assert len(client.get("/lists").get_json()) == 1


def test_create_list_rejects_empty_name(client):
    assert client.post("/lists", json={"name": "  "}).status_code == 400
    assert client.post("/lists", json={}).status_code == 400


def test_add_item_and_totals(client, grocery_list):
    lid = grocery_list["id"]
    r = client.post(f"/lists/{lid}/items", json={
        "name": "Milk", "quantity": 2, "category": "dairy", "price": 320})
    assert r.status_code == 201
    assert r.get_json()["checked"] is False
    client.post(f"/lists/{lid}/items", json={
        "name": "Bread", "quantity": 1, "category": "bakery", "price": 180})
    summary = client.get(f"/lists/{lid}/summary").get_json()
    assert summary["total_items"] == 2
    assert summary["estimated_cost"] == 820
    assert summary["by_category"]["dairy"]["items"] == 1


def test_add_item_rejects_bad_category_and_quantity(client, grocery_list):
    lid = grocery_list["id"]
    r = client.post(f"/lists/{lid}/items", json={
        "name": "X", "quantity": 1, "category": "spaceship"})
    assert r.status_code == 400
    r = client.post(f"/lists/{lid}/items", json={
        "name": "X", "quantity": 0, "category": "dairy"})
    assert r.status_code == 400
    r = client.post(f"/lists/{lid}/items", json={
        "name": "X", "quantity": 1, "category": "dairy", "price": -5})
    assert r.status_code == 400


def test_check_off_updates_totals(client, grocery_list):
    lid = grocery_list["id"]
    item = client.post(f"/lists/{lid}/items", json={
        "name": "Milk", "quantity": 2, "category": "dairy",
        "price": 320}).get_json()
    r = client.patch(f"/lists/{lid}/items/{item['id']}",
                     json={"checked": True})
    assert r.status_code == 200
    assert r.get_json()["checked"] is True
    summary = client.get(f"/lists/{lid}/summary").get_json()
    assert summary["checked"] == 1 and summary["unchecked"] == 0
    assert summary["checked_cost"] == 640


def test_patch_rejects_non_boolean_checked(client, grocery_list):
    lid = grocery_list["id"]
    item = client.post(f"/lists/{lid}/items", json={
        "name": "Milk", "quantity": 1, "category": "dairy"}).get_json()
    r = client.patch(f"/lists/{lid}/items/{item['id']}",
                     json={"checked": "yes"})
    assert r.status_code == 400


def test_missing_list_and_item_404s(client, grocery_list):
    assert client.get("/lists/999").status_code == 404
    assert client.post("/lists/999/items", json={
        "name": "Milk", "quantity": 1, "category": "dairy"}).status_code == 404
    assert client.patch(
        f"/lists/{grocery_list['id']}/items/999",
        json={"checked": True}).status_code == 404


def test_delete_item_and_list(client, grocery_list):
    lid = grocery_list["id"]
    item = client.post(f"/lists/{lid}/items", json={
        "name": "Milk", "quantity": 1, "category": "dairy"}).get_json()
    assert client.delete(f"/lists/{lid}/items/{item['id']}").status_code == 200
    assert client.get(f"/lists/{lid}").get_json()["total_items"] == 0
    assert client.delete(f"/lists/{lid}").status_code == 200
    assert client.get(f"/lists/{lid}").status_code == 404
