"""The car: a rigid chassis on two sprung wheels (SDS 3.1, 4.4).

Layout (chassis-local, +x forward, +y up):

    cabin/roof ┌─────┐
    hood ┌─────┘     └─────┐ rear         three separate BODY shapes
         └─────────────────┘
            (o)       (o)                 two WHEEL circles on groove + damped-spring suspension

Rules: touching terrain with a WHEEL shape is safe. Hull contact is fatal only if it is
meaningful (long enough or hard enough, see CarConfig); a brief brush is survivable. All car
shapes share one collision group, so the car never collides with itself.

Wheel ground contact is measured by *distance* (with hysteresis), not by collision arbiters:
arbiters flicker for a resting wheel, which made torque and jump detection twitchy.
"""

from __future__ import annotations

import math
from dataclasses import dataclass

import pymunk

from . import collision
from .config import CarConfig, SuspensionConfig


@dataclass(frozen=True)
class Contacts:
    front: bool
    rear: bool
    fatal_zone: str | None  # "hood" | "roof" | "rear" when a hull part made a fatal contact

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
        self._filter = pymunk.ShapeFilter(group=collision.CAR_GROUP)
        self.hull_bottom_y = car.hull_bottom_y
        self.groove_top_y = car.hull_bottom_y + car.groove_offset

        # ---- chassis ---------------------------------------------------- #
        length, height = car.chassis_length, car.chassis_height
        moment = pymunk.moment_for_box(car.chassis_mass, (length, height))
        self.chassis = pymunk.Body(car.chassis_mass, moment)
        self.zones: dict[pymunk.Shape, str] = {}
        x_front, x_rear = length / 2.0, -length / 2.0
        hood_len, rear_len = 0.30 * length, 0.25 * length
        parts = {
            "hood": (x_front - hood_len, x_front, 0.50 * height),
            "roof": (x_rear + rear_len, x_front - hood_len, height),
            "rear": (x_rear, x_rear + rear_len, 0.60 * height),
        }
        shapes = []
        for name, (x0, x1, h) in parts.items():
            y0, y1 = self.hull_bottom_y, self.hull_bottom_y + h
            verts = [(x0, y0), (x1, y0), (x1, y1), (x0, y1)]
            shape = pymunk.Poly(self.chassis, verts, radius=0.02)
            shape.friction = car.body_friction
            shape.collision_type = collision.BODY
            shape.filter = self._filter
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
            circle.filter = self._filter
            top = (wx, self.groove_top_y)
            bottom = (wx, self.groove_top_y - susp.travel)
            constraints.append(pymunk.GrooveJoint(self.chassis, body, top, bottom, (0, 0)))
            constraints.append(
                pymunk.DampedSpring(
                    self.chassis, body, top, (0, 0), rest, susp.stiffness, susp.damping
                )
            )
            self.wheels.append(body)
            self.wheel_shapes.append(circle)
        self.front, self.rear = self.wheels
        self._touching = [False, False]

        # ---- place on the ground --------------------------------------- #
        y = ground_y + car.start_clearance_m + car.wheel_radius - self.groove_top_y + rest
        self.chassis.position = (x, y)
        for body, wx in zip(self.wheels, wheel_xs, strict=True):
            body.position = (x + wx, y + self.groove_top_y - rest)

        space.add(self.chassis, *shapes, *self.wheels, *self.wheel_shapes, *constraints)
        self.bodies = [self.chassis, *self.wheels]

    # ---- queries ------------------------------------------------------- #
    @property
    def speed(self) -> float:
        return math.hypot(*self.chassis.velocity)

    def wheel_gaps(self) -> tuple[float, float]:
        """Distance from each tire to the ground (front, rear); negative when pressed in."""
        out = []
        for body in self.wheels:
            q = self.space.point_query_nearest(body.position, 1.5, self._filter)
            out.append(q.distance - self.cfg.wheel_radius if q is not None else math.inf)
        return out[0], out[1]

    def update_wheel_contacts(self) -> tuple[bool, bool]:
        """Touching = within ``wheel_touch_gap``; stays touching until ``wheel_leave_gap``."""
        c = self.cfg
        for i, gap in enumerate(self.wheel_gaps()):
            limit = c.wheel_leave_gap if self._touching[i] else c.wheel_touch_gap
            self._touching[i] = gap <= limit
        return self._touching[0], self._touching[1]

    def hull_contact(self) -> tuple[str | None, float]:
        """(zone, impulse) of the hull touching terrain this substep; (None, 0) if clear."""
        zone: list[str] = []
        impulse = [0.0]

        def cb(arb):
            a, b = arb.shapes
            if a.collision_type == collision.TERRAIN or b.collision_type == collision.TERRAIN:
                other = b if a.collision_type == collision.TERRAIN else a
                zone.append(self.zones.get(other, "hull"))
                impulse[0] = max(impulse[0], arb.total_impulse.length)

        self.chassis.each_arbiter(cb)
        return (zone[0] if zone else None), impulse[0]

    def hull_clearance(self, max_distance: float = 3.0) -> float:
        """Closest distance from any hull corner to the terrain (wheels excluded).

        Exact (perpendicular) distance via Pymunk point queries, filtered so the car's own
        shapes are ignored. Returns ``inf`` when nothing is within ``max_distance``.
        """
        # Early out: one query from the chassis centre. Far from the ground, nothing is close.
        reach = max_distance + 0.5 * math.hypot(self.cfg.chassis_length, self.cfg.chassis_height)
        if self.space.point_query_nearest(self.chassis.position, reach, self._filter) is None:
            return math.inf
        best = math.inf
        for shape in self.zones:
            for v in shape.get_vertices():
                q = self.space.point_query_nearest(
                    self.chassis.local_to_world(v), max_distance, self._filter
                )
                if q is not None:
                    best = min(best, q.distance - shape.radius)
        return best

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
        on landing). Returns the reaction torque for the chassis.
        Forward driving is clockwise, i.e. negative angular velocity in this y-up world.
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

    # ---- poses for rendering (interpolated by the viewer) ------------------ #
    def pose(self) -> CarPose:
        ch = self.chassis
        return CarPose(
            (ch.position.x, ch.position.y), ch.angle,
            tuple((w.position.x, w.position.y) for w in self.wheels),
            tuple(w.angle for w in self.wheels),
        )


@dataclass(frozen=True)
class CarPose:
    """Everything needed to draw the car, so the viewer can blend two physics steps."""

    chassis_pos: tuple[float, float]
    chassis_angle: float
    wheel_pos: tuple[tuple[float, float], tuple[float, float]]
    wheel_angle: tuple[float, float]


def lerp_pose(a: CarPose, b: CarPose, t: float) -> CarPose:
    """Blend two poses (t=0 -> a, t=1 -> b); angles take the short way around."""

    def lp(p, q):
        return (p[0] + (q[0] - p[0]) * t, p[1] + (q[1] - p[1]) * t)

    def la(x, y):
        d = (y - x + math.pi) % (2.0 * math.pi) - math.pi
        return x + d * t

    return CarPose(
        lp(a.chassis_pos, b.chassis_pos), la(a.chassis_angle, b.chassis_angle),
        (lp(a.wheel_pos[0], b.wheel_pos[0]), lp(a.wheel_pos[1], b.wheel_pos[1])),
        (la(a.wheel_angle[0], b.wheel_angle[0]), la(a.wheel_angle[1], b.wheel_angle[1])),
    )
