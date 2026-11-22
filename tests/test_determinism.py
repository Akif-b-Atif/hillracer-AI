from hillflip.sim.config import SimConfig
from hillflip.sim.determinism import random_actions, rollout
from hillflip.sim.world import World


def test_same_seed_same_actions_is_bit_identical():
    cfg = SimConfig()
    acts = random_actions(7, 600)
    _, d1, _ = rollout(cfg, 7, acts)
    _, d2, _ = rollout(cfg, 7, acts)
    assert d1 == d2


def test_different_seed_diverges():
    cfg = SimConfig()
    acts = random_actions(1, 300)
    assert rollout(cfg, 1, acts)[1] != rollout(cfg, 2, acts)[1]


def test_different_actions_diverge():
    cfg = SimConfig()
    assert rollout(cfg, 3, [0] * 120)[1] != rollout(cfg, 3, [1] * 120)[1]


def lifted_world(seed=0, height=30.0):
    """A world whose car is high above the ground, so it stays airborne for a while."""
    w = World(SimConfig(), seed)
    for b in w.car.bodies:
        b.position = (b.position.x, b.position.y + height)
    return w


def test_each_action_has_distinct_effect():
    omegas = {}
    for a in range(4):
        w = lifted_world()
        for _ in range(30):
            w.step(a)
        assert not w.contacts.grounded, "test premise: car must be airborne"
        omegas[a] = w.state.omega
    assert omegas[1] > 0 > omegas[2]  # up raises the hood (+), down lowers it (-)
    assert abs(omegas[0]) < 1e-6  # free rotation: nothing applied
    assert abs(omegas[3]) < 1e-6  # both keys with no spin: nothing to damp


def test_both_keys_damp_spin():
    w = lifted_world()
    for _ in range(20):
        w.step(1)
    spinning = abs(w.state.omega)
    for _ in range(30):
        w.step(3)
    assert abs(w.state.omega) < spinning * 0.2


def test_free_spin_conserves_angular_momentum_while_airborne():
    w = lifted_world()
    for _ in range(10):
        w.step(1)
    for _ in range(8):  # let the key-release ramp (0.06 s) finish before measuring
        w.step(0)
    before = w.car.angular_momentum()
    for _ in range(20):
        w.step(0)
    assert not w.contacts.grounded, "test premise: car must be airborne"
    after = w.car.angular_momentum()
    # Only the small linear air drag (about 0.7% over 20 steps) may remove momentum.
    assert abs(after - before) < 0.015 * abs(before)


def test_fixed_timestep_and_run_end_is_sticky():
    cfg = SimConfig()
    w = World(cfg, 0)
    s = w.step(0)
    assert abs(s.time - cfg.physics.dt) < 1e-15
    w.end_reason = type(w.end_reason)(3)
    frozen = w.step(1)
    assert frozen.step == s.step  # no advance after the run ended
