"""Mock FleetMind Ops API for QA practice. Data is lost when the server stops."""

import os
import time
import uuid
from datetime import datetime, timezone
from typing import Literal

from fastapi import Depends, FastAPI, HTTPException
from fastapi.security import APIKeyHeader
from pydantic import BaseModel, Field

app = FastAPI(title="FleetMind Ops API")

# The valid API key: taken from the environment, or a default for local use.
API_KEY = os.getenv("FLEETMIND_API_KEY", "test-key-123")

# Test mode turns on POST /test/reset. It is on ("1") by default because this
# is a local practice project.
TEST_MODE = os.getenv("FLEETMIND_TEST_MODE", "1") == "1"

# Rate limit: requests allowed per 10 seconds per key (set FLEETMIND_RATE_LIMIT to change).
MAX_REQUESTS = int(os.getenv("FLEETMIND_RATE_LIMIT", "10"))
WINDOW_SECONDS = 10

# In-memory "database".
shipments = {}      # shipment id -> shipment
request_times = {}  # API key -> times of its recent requests

# Reads the X-API-Key header. auto_error=False lets us return 401 ourselves.
api_key_header = APIKeyHeader(name="X-API-Key", auto_error=False)


# What the client sends. FastAPI returns 422 if it does not match.
class ShipmentIn(BaseModel):
    origin: str
    destination: str
    weight_kg: float = Field(gt=0)  # gt means "greater than"
    priority: Literal["standard", "express"]


# What the API returns: the input fields plus three generated ones.
class Shipment(ShipmentIn):
    id: str
    status: str
    created_at: datetime


# Runs before every /shipments endpoint: checks the key, then the rate limit.
async def check_access(key: str | None = Depends(api_key_header)):
    if key != API_KEY:
        raise HTTPException(status_code=401, detail="Missing or invalid API key")

    now = time.monotonic()
    # Keep only the requests made within the last 10 seconds.
    recent = [t for t in request_times.get(key, []) if now - t < WINDOW_SECONDS]
    request_times[key] = recent

    if len(recent) >= MAX_REQUESTS:
        raise HTTPException(status_code=429, detail="Rate limit exceeded")
    recent.append(now)  # rejected requests are not counted


@app.get("/health")
async def health():
    return {"status": "ok"}


# Lets tests start with a clean rate limit. Shipments are not deleted.
@app.post("/test/reset")
async def reset_rate_limit():
    if not TEST_MODE:
        # Act as if this endpoint does not exist.
        raise HTTPException(status_code=404, detail="Not Found")
    request_times.clear()
    return {"status": "reset"}


@app.post("/shipments", status_code=201, dependencies=[Depends(check_access)])
async def create_shipment(data: ShipmentIn) -> Shipment:
    shipment = Shipment(
        **data.model_dump(),
        id=str(uuid.uuid4()),
        status="created",
        created_at=datetime.now(timezone.utc),
    )
    shipments[shipment.id] = shipment
    return shipment


@app.get("/shipments", dependencies=[Depends(check_access)])
async def list_shipments() -> list[Shipment]:
    return list(shipments.values())


@app.get("/shipments/{shipment_id}", dependencies=[Depends(check_access)])
async def get_shipment(shipment_id: str) -> Shipment:
    if shipment_id not in shipments:
        raise HTTPException(status_code=404, detail="Shipment not found")
    return shipments[shipment_id]
