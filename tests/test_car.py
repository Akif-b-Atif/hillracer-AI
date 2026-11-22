import math

import pytest

from hillflip.sim import fuel as fuel_model
from hillflip.sim.config import FuelConfig, SimConfig
from hillflip.sim.state import EndReason
from hillflip.sim.world import World


def run(w, steps, action=0):
    for _ in range(steps):
        w.step(action)
    return w


def flat_world(seed=0):
    cfg = SimConfig()
    cfg.terrain.spawn_flat_m = 1.0e6  # perfectly flat for the whole test
    return World(cfg, seed)


def lifted(w, height):
    for b in w.car.bodies:
        b.position = (b.position.x, b.position.y + height)
    return w


# ---- fuel model ----------------------------------------------------------- #
def test_target_speed_is_monotonic_and_bounded():
    c = FuelConfig()
    assert fuel_model.target_speed(0.0, c) is None
    assert fuel_model.target_speed(c.capacity, c) == pytest.approx(c.v_max)
    speeds = [fuel_model.target_speed(f, c) for f in (1, 10, 25, 50, 75, 100)]
    assert speeds == sorted(speeds)
    assert c.v_min < speeds[0] < speeds[-1]


def test_burn_only_while_moving_and_rises_with_speed():
    c = FuelConfig()
    assert fuel_model.burn_rate(0.0, c) == 0.0
    assert fuel_model.burn_rate(20.0, c) > fuel_model.burn_rate(5.0, c) > c.base_burn
    # SDS 4.3: about 1.2 units/s at 20 m/s => a full tank lasts roughly 80 s of cruising
    assert fuel_model.burn_rate(20.0, c) == pytest.approx(1.2)


# ---- driving -------------------------------------------------------------- #
def test_car_settles_on_flat_ground_on_both_wheels():
    w = run(flat_world(), 40)
    assert not w.state.done
    assert w.contacts.front and w.contacts.rear
    assert 0.4 < w.state.y < 0.9
    assert abs(w.state.angle) < 0.15


def test_car_accelerates_toward_target_speed_and_burns_fuel():
    w = flat_world()
    run(w, 120)
    speed = math.hypot(w.state.vx, w.state.vy)
    assert 9.0 < speed < 20.0
    assert w.state.fuel < w.config.fuel.capacity
    run(w, 480)  # long straight run reaches the cap but never wildly exceeds it
    assert not w.state.done
    assert w.state.vx <= w.config.fuel.v_max + 1.5


def test_empty_tank_cuts_the_motor():
    on = run(flat_world(), 100)
    off = flat_world()
    run(off, 100)
    off.fuel = 0.0
    run(on, 60)
    run(off, 60)
    assert off.state.vx <= 15.5  # no further acceleration (only ~15 m/s already reached)
    assert on.state.vx > off.state.vx + 2.0


def test_wheels_only_get_torque_when_grounded():
    w = lifted(flat_world(), 30.0)
    run(w, 20)
    assert not w.contacts.grounded
    assert abs(w.car.front.angular_velocity) < 1e-6
    assert abs(w.car.rear.angular_velocity) < 1e-6
    assert abs(w.state.omega) < 1e-6  # no motor reaction while airborne


# ---- landing and death ---------------------------------------------------- #
def test_landing_on_the_wheels_is_safe():
    w = lifted(flat_world(), 1.5)
    run(w, 150)
    assert w.state.end_reason == EndReason.RUNNING
    assert w.death_zone is None


@pytest.mark.parametrize("angle", [math.pi, math.pi / 2, -math.pi / 2 * 1.2])
def test_hull_touching_terrain_is_fatal_and_sticky(angle):
    w = flat_world()
    ch = w.chassis
    cx, cy = ch.position.x, ch.position.y + 1.2
    ch.position = (cx, cy)
    ch.angle = angle
    half = w.config.car.wheelbase / 2
    rest = 0.65 * w.config.suspension.travel
    for wheel, wx in zip(w.car.wheels, (half, -half), strict=True):
        wheel.position = ch.local_to_world((wx, -0.1 - rest))
    for _ in range(200):
        w.step(0)
        if w.state.done:
            break
    assert w.state.end_reason == EndReason.DEATH_BODY
    assert w.death_zone in {"hood", "roof", "rear"}
    step = w.state.step
    assert w.step(1).step == step  # no advance after death


def test_kill_plane_ends_the_run():
    w = flat_world()
    w.chassis.position = (w.chassis.position.x, w.config.physics.kill_plane_y - 5.0)
    w.step(0)
    assert w.state.end_reason == EndReason.OUT_OF_BOUNDS


def test_stall_after_moving_then_standing_still():
    w = flat_world()
    run(w, 80)  # has moved
    w.fuel = 0.0
    for b in w.car.bodies:
        b.velocity = (0, 0)
        b.angular_velocity = 0.0
    run(w, 150)
    assert w.state.end_reason == EndReason.STALL


def test_no_stall_before_the_car_has_moved():
    w = flat_world()
    w.fuel = 0.0  # engine dead from the start: car never moves, but also never "stalls"
    run(w, 200)
    assert w.state.end_reason == EndReason.RUNNING


def test_state_reports_wheel_contacts():
    w = run(flat_world(), 40)
    assert w.state.front_contact and w.state.rear_contact
    w = lifted(flat_world(), 30.0)
    run(w, 5)
    assert not w.state.front_contact and not w.state.rear_contact
