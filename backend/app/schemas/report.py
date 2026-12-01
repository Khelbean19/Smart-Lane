"""Traffic statistics response models."""

from pydantic import BaseModel


class HourlyCount(BaseModel):
    hour: str
    two_w: int
    four_w: int
    other: int


class Peak(BaseModel):
    hour: str
    vehicles: int
    two_w_share: int


class TrafficSummary(BaseModel):
    total_vehicles: int
    two_w: int
    four_w: int
    hourly: list[HourlyCount]
    peak: Peak | None
    emergency_activations: int
