"""Car drawing helpers shared by the viewers. Reads poses only; never mutates the sim.

The car is drawn from a ``CarPose`` (not the live physics bodies) so the game can blend two
fixed simulation steps and the picture stays smooth whatever the display frame rate is.
"""

from __future__ import annotations

import math

from hillflip.sim.car import Car, CarPose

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


def _local_to_world(pose: CarPose, p: tuple[float, float]) -> tuple[float, float]:
    c, s = math.cos(pose.chassis_angle), math.sin(pose.chassis_angle)
    return (pose.chassis_pos[0] + p[0] * c - p[1] * s, pose.chassis_pos[1] + p[0] * s + p[1] * c)


def draw_car(pg, surf, car: Car, pose: CarPose, cam_x: float, cam_y: float, scale: float,
             death_zone: str | None = None) -> None:
    size = surf.get_size()

    def tf(p):
        return world_to_screen(p[0], p[1], cam_x, cam_y, scale, size)

    r = car.cfg.wheel_radius
    # Suspension struts (groove axis), drawn under everything.
    for wx_world, wheel_pos in zip((car.front, car.rear), pose.wheel_pos, strict=True):
        local_x = car.chassis.world_to_local(wx_world.position).x  # fixed by the groove
        top = _local_to_world(pose, (local_x, car.groove_top_y))
        pg.draw.line(surf, (110, 116, 135), tf(top), tf(wheel_pos), max(2, int(scale * 0.08)))

    # Hull: three zones, each its own polygon.
    for shape, zone in car.zones.items():
        pts = [tf(_local_to_world(pose, (v.x, v.y))) for v in shape.get_vertices()]
        pg.draw.polygon(surf, ZONE_COLORS[zone], pts)
        width = 4 if zone == death_zone else 2
        pg.draw.polygon(surf, DEATH_COLOR if zone == death_zone else OUTLINE, pts, width)

    # Wheels with a spoke so rotation is visible.
    for wheel_pos, a in zip(pose.wheel_pos, pose.wheel_angle, strict=True):
        cx, cy = tf(wheel_pos)
        pg.draw.circle(surf, TIRE, (cx, cy), r * scale)
        pg.draw.circle(surf, RIM, (cx, cy), r * scale * 0.55, max(1, int(scale * 0.06)))
        spoke = r * scale * 0.55
        pg.draw.line(surf, RIM, (cx, cy), (cx + math.cos(-a) * spoke, cy + math.sin(-a) * spoke), 2)
