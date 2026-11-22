"""The car: a rigid chassis on two sprung wheels (SDS 3.1, 4.4).

Layout (chassis-local, +x forward, +y up):

    cabin/roof ┌─────┐
    hood ┌─────┘     └─────┐ rear         three separate BODY shapes (fatal on terrain contact)
         └─────────────────┘
            (o)       (o)                 two WHEEL circles on groove + damped-spring suspension

Rules: touching terrain with a WHEEL shape is safe; touching it with any BODY shape is
fatal (checked by the world). All car shapes share one collision group, so the car never
collides with itself.
"""

from __future__ import annotations

import math
from dataclasses import dataclass

import pymunk

from . import collision
from .config import CarConfig, SuspensionConfig

BODY_BOTTOM_Y = -0.15  # underside of the hull, chassis-local
GROOVE_TOP_Y = -0.10  # where each suspension groove starts, chassis-local


@dataclass(frozen=True)
class Contacts:
    front: bool
    rear: bool
    fatal_zone: str | None  # "hood" | "roof" | "rear" if a BODY shape touches terrain

    @property
    def grounded(self) -> bool:
        return self.front or self.rear


class Car:
    def __init__(
        self,
        space: pymunk.Space,
        car: CarConfig,
        susp: SuspensionConfig,
        x: float,
        ground_y: float,
    ) -> None:
        self.cfg = car
        self.susp = susp
        self.space = space
        flt = pymunk.ShapeFilter(group=collision.CAR_GROUP)

        # ---- chassis ---------------------------------------------------- #
        length, height = car.chassis_length, car.chassis_height
        moment = pymunk.moment_for_box(car.chassis_mass, (length, height))
        self.chassis = pymunk.Body(car.chassis_mass, moment)
        self.zones: dict[pymunk.Shape, str] = {}
        x_front, x_rear = length / 2.0, -length / 2.0
        hood_len, rear_len = 0.33 * length, 0.27 * length
        parts = {
            "hood": (x_front - hood_len, x_front, 0.50 * height),
            "roof": (x_rear + rear_len, x_front - hood_len, height),
            "rear": (x_rear, x_rear + rear_len, 0.60 * height),
        }
        shapes = []
        for name, (x0, x1, h) in parts.items():
            y0, y1 = BODY_BOTTOM_Y, BODY_BOTTOM_Y + h
            verts = [(x0, y0), (x1, y0), (x1, y1), (x0, y1)]
            shape = pymunk.Poly(self.chassis, verts, radius=0.02)
            shape.friction = car.body_friction
            shape.collision_type = collision.BODY
            shape.filter = flt
            self.zones[shape] = name
            shapes.append(shape)

        # ---- wheels + suspension --------------------------------------- #
        rest = susp.rest_fraction * susp.travel
        wheel_xs = (car.wheelbase / 2.0, -car.wheelbase / 2.0)  # front, rear
        self.wheels: list[pymunk.Body] = []
        self.wheel_shapes: list[pymunk.Circle] = []
        constraints = []
        for wx in wheel_xs:
            moment_w = pymunk.moment_for_circle(car.wheel_mass, 0, car.wheel_radius)
            body = pymunk.Body(car.wheel_mass, moment_w)
            circle = pymunk.Circle(body, car.wheel_radius)
            circle.friction = car.wheel_friction
            circle.collision_type = collision.WHEEL
            circle.filter = flt
            top = (wx, GROOVE_TOP_Y)
            bottom = (wx, GROOVE_TOP_Y - susp.travel)
            constraints.append(pymunk.GrooveJoint(self.chassis, body, top, bottom, (0, 0)))
            constraints.append(
                pymunk.DampedSpring(
                    self.chassis, body, top, (0, 0), rest, susp.stiffness, susp.damping
                )
            )
            self.wheels.append(body)
            self.wheel_shapes.append(circle)
        self.front, self.rear = self.wheels

        # ---- place on the ground --------------------------------------- #
        y = ground_y + car.start_clearance_m + car.wheel_radius - GROOVE_TOP_Y + rest
        self.chassis.position = (x, y)
        for body, wx in zip(self.wheels, wheel_xs, strict=True):
            body.position = (x + wx, y + GROOVE_TOP_Y - rest)

        space.add(self.chassis, *shapes, *self.wheels, *self.wheel_shapes, *constraints)
        self.bodies = [self.chassis, *self.wheels]

    # ---- queries ------------------------------------------------------- #
    @property
    def speed(self) -> float:
        return math.hypot(*self.chassis.velocity)

    def contacts(self) -> Contacts:
        """Which wheels touch terrain, and whether any hull part does. Call after a step."""
        wheels = []
        for body in self.wheels:
            hit: list[int] = []

            def cb(arb, hit=hit):
                if any(s.collision_type == collision.TERRAIN for s in arb.shapes):
                    hit.append(1)

            body.each_arbiter(cb)
            wheels.append(bool(hit))

        zone: list[str] = []

        def cb_body(arb):
            a, b = arb.shapes
            if a.collision_type == collision.TERRAIN or b.collision_type == collision.TERRAIN:
                other = b if a.collision_type == collision.TERRAIN else a
                zone.append(self.zones.get(other, "hull"))

        self.chassis.each_arbiter(cb_body)
        return Contacts(wheels[0], wheels[1], zone[0] if zone else None)

    def mass_center(self) -> tuple[float, float]:
        mt = sum(b.mass for b in self.bodies)
        cx = sum(b.mass * b.position.x for b in self.bodies) / mt
        cy = sum(b.mass * b.position.y for b in self.bodies) / mt
        return cx, cy

    def angular_momentum(self) -> float:
        """Total angular momentum about the car's centre of mass (for invariants/tests)."""
        cx, cy = self.mass_center()
        total = 0.0
        for b in self.bodies:
            rx, ry = b.position.x - cx, b.position.y - cy
            total += b.moment * b.angular_velocity
            total += b.mass * (rx * b.velocity.y - ry * b.velocity.x)
        return total

    # ---- forces -------------------------------------------------------- #
    def drive(self, v_target: float | None, front: bool, rear: bool) -> float:
        """Torque each *grounded* wheel toward ``v_target`` (m/s forward).

        A wheel that is off the ground gets no torque (it would spin up and cause a bounce
        on landing). Returns the total reaction torque for the chassis.

        Forward driving is clockwise, i.e. negative angular velocity in this y-up world.
        The motor reacts on the chassis, so the nose lifts under hard acceleration.
        """
        c = self.cfg
        reaction = 0.0
        for body, grounded in zip(self.wheels, (front, rear), strict=True):
            tau = 0.0
            if grounded and v_target is not None:
                err = (-v_target / c.wheel_radius) - body.angular_velocity
                hi = c.drive_brake_ratio * c.drive_max_torque
                tau = max(-c.drive_max_torque, min(hi, c.drive_gain * err))
            body.torque = tau
            reaction -= c.drive_reaction * tau
        return reaction

    def apply_drag(self, linear: float, angular: float, dt: float) -> None:
        """Manual air drag. Never use space.damping: it also damps rotation (SDS 3.2)."""
        for b in self.bodies:
            b.velocity = b.velocity * (1.0 - linear * dt)
            if angular:
                b.angular_velocity *= 1.0 - angular * dt
