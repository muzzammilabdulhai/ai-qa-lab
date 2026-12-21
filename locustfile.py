import random

from locust import HttpUser, between, task

# Same key the API uses by default.
HEADERS = {"X-API-Key": "test-key-123"}


class FleetMindUser(HttpUser):
    # Each simulated user pauses 1 to 2 seconds between tasks.
    wait_time = between(1, 2)

    def on_start(self):
        # Runs once per user when it starts: ids of shipments this user created.
        self.shipment_ids = []

    # The number in @task is the weight: a higher weight runs more often.
    @task(1)
    def health(self):
        self.client.get("/health")

    @task(3)
    def create_shipment(self):
        data = {
            "origin": "Karachi",
            "destination": "Lahore",
            "weight_kg": 12.5,
            "priority": "express",
        }
        with self.client.post("/shipments", json=data, headers=HEADERS, catch_response=True) as response:
            if response.status_code == 201:
                self.shipment_ids.append(response.json()["id"])  # remember it for get_shipment
            else:
                response.failure(f"Expected 201, got {response.status_code}")

    @task(2)
    def get_shipment(self):
        if not self.shipment_ids:
            return  # nothing created yet, so skip this turn
        shipment_id = random.choice(self.shipment_ids)
        # name= groups all ids under one row in the Locust report.
        self.client.get(f"/shipments/{shipment_id}", headers=HEADERS, name="/shipments/{id}")
