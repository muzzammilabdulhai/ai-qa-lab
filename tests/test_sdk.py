import pytest

import fleetmind_sdk
from fleetmind_sdk import (
    AuthError,
    FleetMindClient,
    FleetMindConnectionError,
    NotFoundError,
    ValidationError,
)

# Every test in this file is part of the regression suite.
pytestmark = pytest.mark.regression


@pytest.fixture
def client(base_url, api_headers):
    # An SDK client with the correct key.
    return FleetMindClient(base_url, api_key=api_headers["X-API-Key"])


def test_version():
    # The SDK reports version 1.0.0.
    assert fleetmind_sdk.__version__ == "1.0.0"


def test_create_and_get_shipment(client):
    # A shipment created through the SDK can be fetched back with the same data.
    created = client.create_shipment("Karachi", "Lahore", 12.5, "express")
    assert created["status"] == "created"
    assert client.get_shipment(created["id"]) == created


def test_key_from_environment(base_url, api_headers, monkeypatch):
    # With no api_key given, the client reads FLEETMIND_API_KEY.
    monkeypatch.setenv("FLEETMIND_API_KEY", api_headers["X-API-Key"])
    client = FleetMindClient(base_url)
    assert client.api_key == api_headers["X-API-Key"]
    assert isinstance(client.list_shipments(), list)  # works, so the key was accepted


def test_wrong_key_raises_auth_error(base_url):
    # A wrong key raises AuthError (401).
    with pytest.raises(AuthError):
        FleetMindClient(base_url, api_key="wrong-key").list_shipments()


def test_unknown_id_raises_not_found(client):
    # An id that does not exist raises NotFoundError (404).
    with pytest.raises(NotFoundError):
        client.get_shipment("999999")


def test_zero_weight_raises_validation_error(client):
    # Weight 0 raises ValidationError (422).
    with pytest.raises(ValidationError):
        client.create_shipment("Karachi", "Lahore", 0, "express")


def test_unreachable_api_raises_connection_error():
    # Nothing listens on port 9999, so the client raises FleetMindConnectionError.
    with pytest.raises(FleetMindConnectionError):
        FleetMindClient("http://127.0.0.1:9999", api_key="test-key-123").health()
