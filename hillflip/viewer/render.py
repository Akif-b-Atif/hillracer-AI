"""Car drawing helpers shared by the viewers (M2). Reads state only; never mutates the sim."""

from __future__ import annotations

import math

from hillflip.sim.car import Car

ZONE_COLORS = {"hood": (214, 84, 84), "roof": (236, 110, 100), "rear": (186, 66, 72)}
OUTLINE = (20, 24, 36)
TIRE = (28, 30, 40)
RIM = (205, 210, 225)
DEATH_COLOR = (255, 235, 90)


def world_to_screen(x: float, y: float, cam_x: float, cam_y: float, scale: float,
                    size: tuple[int, int]) -> tuple[float, float]:
    """Same camera transform as the terrain viewer (ground line at 62% of the height)."""
    w, h = size
    return ((x - cam_x) * scale + w / 2.0, h * 0.62 - (y - cam_y) * scale)


def draw_car(pg, surf, car: Car, cam_x: float, cam_y: float, scale: float,
             death_zone: str | None = None) -> None:
    size = surf.get_size()

    def tf(p):
        return world_to_screen(p[0], p[1], cam_x, cam_y, scale, size)

    # Suspension struts (groove axis), drawn under everything.
    for wheel in car.wheels:
        top_x = wheel.position.x
        local = car.chassis.world_to_local(wheel.position)
        top_local = (local.x, -0.10)
        top = car.chassis.local_to_world(top_local)
        pg.draw.line(surf, (110, 116, 135), tf((top.x, top.y)), tf((top_x, wheel.position.y)),
                     max(2, int(scale * 0.08)))

    # Hull: three zones, each its own polygon.
    for shape, zone in car.zones.items():
        pts = [tf(car.chassis.local_to_world(v)) for v in shape.get_vertices()]
        pg.draw.polygon(surf, ZONE_COLORS[zone], pts)
        width = 4 if zone == death_zone else 2
        pg.draw.polygon(surf, DEATH_COLOR if zone == death_zone else OUTLINE, pts, width)

    # Wheels with a spoke so rotation is visible.
    r = car.cfg.wheel_radius
    for wheel in car.wheels:
        cx, cy = tf((wheel.position.x, wheel.position.y))
        pg.draw.circle(surf, TIRE, (cx, cy), r * scale)
        pg.draw.circle(surf, RIM, (cx, cy), r * scale * 0.55, max(1, int(scale * 0.06)))
        a = wheel.angle
        spoke = r * scale * 0.55
        pg.draw.line(surf, RIM, (cx, cy), (cx + math.cos(-a) * spoke, cy + math.sin(-a) * spoke), 2)
