import math

import pytest

from hillflip.sim.config import SimConfig, TorqueConfig
from hillflip.sim.controls import TiltController
from hillflip.sim.state import Action
from hillflip.sim.world import World

DT = 1.0 / 60.0


def torques(actions, cfg=None):
    c = TiltController(cfg or TorqueConfig())
    return [c.update(Action(a), DT) for a in actions]


def lifted(height=60.0):
    w = World(SimConfig(), 0)
    for b in w.car.bodies:
        b.position = (b.position.x, b.position.y + height)
    return w


# ---- controller ----------------------------------------------------------- #
def test_up_ramps_smoothly_to_its_peak_without_overshoot():
    cfg = TorqueConfig()
    t = torques([1] * 30)
    assert all(b >= a for a, b in zip(t, t[1:], strict=False))  # monotonic
    assert t[-1] == pytest.approx(cfg.up_peak)
    assert max(t) <= cfg.up_peak + 1e-9
    n_ramp = next(i for i, x in enumerate(t) if x >= cfg.up_peak - 1e-9) + 1
    assert n_ramp * DT == pytest.approx(cfg.up_ramp_s, abs=DT)


def test_down_is_stronger_faster_and_overshoots_on_press():
    cfg = TorqueConfig()
    down = [-x for x in torques([2] * 40)]
    peak_down = cfg.up_peak * cfg.down_peak_ratio
    assert max(down) > peak_down * 1.05, "press spike should exceed the steady torque"
    assert down[-1] == pytest.approx(peak_down)  # spike has decayed by 40 steps
    assert down[2] > torques([1] * 3)[2] * 3, "tilt-down must bite much faster than tilt-up"


def test_overshoot_fires_again_on_each_new_press():
    cfg = TorqueConfig()
    t = [-x for x in torques([2] * 30 + [0] * 10 + [2] * 6)]
    steady = cfg.up_peak * cfg.down_peak_ratio
    expected_first = (DT / cfg.down_ramp_s + cfg.down_overshoot) * steady
    assert t[40] == pytest.approx(expected_first)  # ramp restarts, spike fires again
    assert max(t[40:]) > steady * 1.05


def test_release_decays_quickly_and_both_keys_apply_no_tilt():
    cfg = TorqueConfig()
    t = torques([2] * 30 + [0] * 10)
    assert t[-1] == 0.0
    assert abs(t[30 + math.ceil(cfg.release_s / DT) + 1]) < 1e-9
    b = torques([1] * 30 + [3] * 10)
    assert b[-1] == 0.0  # BOTH is damping only, no tilt torque


def test_tap_response_is_much_larger_for_down_than_up():
    up_tap = sum(torques([1] * 6 + [0] * 10)) * DT  # angular impulse
    down_tap = -sum(torques([2] * 6 + [0] * 10)) * DT
    assert down_tap > 3.0 * up_tap


def test_controller_is_deterministic():
    seq = [1, 1, 2, 2, 3, 0, 2, 1, 0, 3] * 10
    assert torques(seq) == torques(seq)


# ---- in the world --------------------------------------------------------- #
def test_state_exposes_the_ramp_levels():
    w = lifted()
    w.step(1)
    s = w.state
    assert 0.0 < s.tilt_up < 1.0 and s.tilt_down == 0.0
    for _ in range(30):
        w.step(2)
    assert w.state.tilt_down == pytest.approx(1.0) and w.state.tilt_up == 0.0


def test_ground_contact_scales_tilt_torque_down():
    def omega_after(make_world, action):
        w = make_world()
        for _ in range(30):  # settle (ground) or fall (air) first
            w.step(0)
        grounded_before = w.contacts.grounded
        for _ in range(8):
            w.step(action)
        return w.state.omega, grounded_before

    air_up, air_grounded = omega_after(lifted, 1)
    air_none, _ = omega_after(lifted, 0)
    flat_up, flat_grounded = omega_after(lambda: World(SimConfig(), 0), 1)
    flat_none, _ = omega_after(lambda: World(SimConfig(), 0), 0)
    assert flat_grounded and not air_grounded, "test premise"
    # Compare against a no-input twin so the motor's own reaction torque cancels out.
    assert (air_up - air_none) > 3.0 * abs(flat_up - flat_none)


def _flip(action, direction):
    """Hold ``action`` until a full rotation (``direction`` = +1 hood-up, -1 hood-down) is done."""
    w = lifted()
    acc, last, n = 0.0, w.state.angle, 0
    while abs(acc) < 2 * math.pi and n < 600:
        s = w.step(action)
        acc += (s.angle - last + math.pi) % (2 * math.pi) - math.pi
        last = s.angle
        n += 1
    assert acc * direction > 0
    return w, n * DT


def test_front_flip_is_faster_than_backflip_and_both_keys_can_stop_the_spin():
    w_front, t_front = _flip(2, -1)
    w_back, t_back = _flip(1, +1)
    assert 0.6 < t_front < 1.4 and 0.8 < t_back < 1.8
    assert t_front < t_back  # the volatile key spins the car up faster
    for w in (w_front, w_back):
        n = 0
        while abs(w.state.omega) > 0.3 and n < 120:
            w.step(3)
            n += 1
        assert abs(w.state.omega) <= 0.3, "BOTH keys should be able to stop the spin"


def test_handsfree_air_time_keeps_rotation_untouched():
    w = lifted()
    for _ in range(10):
        w.step(2)
    for _ in range(8):  # key release ramp
        w.step(0)
    omega = w.state.omega
    for _ in range(40):
        w.step(0)
    assert w.state.tilt_up == 0.0 and w.state.tilt_down == 0.0
    assert w.state.omega == pytest.approx(omega, rel=0.02)  # only 2% air drag acts
