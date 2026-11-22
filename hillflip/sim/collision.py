"""Collision categories shared by the car and the terrain (SDS 3.1)."""

TERRAIN = 1  # static ground segments
WHEEL = 2  # tires: safe to touch the ground
BODY = 3  # hood, cabin/roof, rear: fatal on ground contact

CAR_GROUP = 1  # all car shapes share a group so the car never collides with itself
