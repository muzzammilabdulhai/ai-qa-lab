import os

import requests


# Custom errors. All inherit from FleetMindError, so one "except" can catch them all.
class FleetMindError(Exception):
    """Base class for every SDK error."""


class AuthError(FleetMindError):
    """401: the API key is missing or wrong."""


class NotFoundError(FleetMindError):
    """404: the thing you asked for does not exist."""


class ValidationError(FleetMindError):
    """422: the data you sent is invalid."""


class RateLimitError(FleetMindError):
    """429: too many requests."""


class FleetMindConnectionError(FleetMindError):
    """The API could not be reached."""


# Which error to raise for which status code.
ERRORS = {401: AuthError, 404: NotFoundError, 422: ValidationError, 429: RateLimitError}


class FleetMindClient:
    def __init__(self, base_url, api_key=None):
        self.base_url = base_url.rstrip("/")
        # No key given? Use the FLEETMIND_API_KEY environment variable (may be None).
        self.api_key = os.getenv("FLEETMIND_API_KEY") if api_key is None else api_key

    def _request(self, method, path, **kwargs):
        # Send one request, turn problems into our own errors, return the JSON.
        headers = {"X-API-Key": self.api_key} if self.api_key is not None else {}
        try:
            response = requests.request(
                method, self.base_url + path, headers=headers, timeout=5, **kwargs
            )
        except requests.exceptions.RequestException as error:
            raise FleetMindConnectionError(f"Cannot reach {self.base_url}: {error}") from error

        if response.status_code in ERRORS:
            raise ERRORS[response.status_code](response.text)
        if not response.ok:
            raise FleetMindError(f"Unexpected status {response.status_code}: {response.text}")
        return response.json()

    def health(self):
        return self._request("GET", "/health")

    def create_shipment(self, origin, destination, weight_kg, priority):
        data = {
            "origin": origin,
            "destination": destination,
            "weight_kg": weight_kg,
            "priority": priority,
        }
        return self._request("POST", "/shipments", json=data)

    def get_shipment(self, shipment_id):
        return self._request("GET", f"/shipments/{shipment_id}")

    def list_shipments(self):
        return self._request("GET", "/shipments")
