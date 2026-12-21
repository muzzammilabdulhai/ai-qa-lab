import pytest
import requests

# Every test in this file is part of the regression suite.
pytestmark = pytest.mark.regression

# Shipment data reused by the tests.
SHIPMENT = {
    "origin": "Karachi",
    "destination": "Lahore",
    "weight_kg": 12.5,
    "priority": "express",
}


def create_shipment(base_url, api_headers):
    # Helper (not a test): create one shipment and return the response.
    return requests.post(f"{base_url}/shipments", json=SHIPMENT, headers=api_headers, timeout=5)


@pytest.mark.smoke
def test_create_shipment(base_url, api_headers):
    # A new shipment returns 201 with an id, status "created" and the data we sent.
    response = create_shipment(base_url, api_headers)
    assert response.status_code == 201
    body = response.json()
    assert body["id"]
    assert body["status"] == "created"
    for field, value in SHIPMENT.items():
        assert body[field] == value


@pytest.mark.smoke
def test_get_shipment(base_url, api_headers):
    # A created shipment can be fetched by id with the same data.
    created = create_shipment(base_url, api_headers)
    assert created.status_code == 201
    shipment_id = created.json()["id"]
    response = requests.get(f"{base_url}/shipments/{shipment_id}", headers=api_headers, timeout=5)
    assert response.status_code == 200
    assert response.json() == created.json()


def test_list_shipments(base_url, api_headers):
    # A created shipment appears in the list of all shipments.
    created = create_shipment(base_url, api_headers)
    assert created.status_code == 201
    response = requests.get(f"{base_url}/shipments", headers=api_headers, timeout=5)
    assert response.status_code == 200
    assert created.json()["id"] in [s["id"] for s in response.json()]


def test_get_unknown_shipment(base_url, api_headers):
    # An id that does not exist returns 404.
    response = requests.get(f"{base_url}/shipments/999999", headers=api_headers, timeout=5)
    assert response.status_code == 404


def test_missing_api_key(base_url):
    # A request without the X-API-Key header returns 401.
    response = requests.get(f"{base_url}/shipments", timeout=5)
    assert response.status_code == 401


def test_wrong_api_key(base_url):
    # A request with a wrong key returns 401.
    response = requests.get(f"{base_url}/shipments", headers={"X-API-Key": "wrong-key"}, timeout=5)
    assert response.status_code == 401
