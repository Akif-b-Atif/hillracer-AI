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


def test_each_action_has_distinct_effect():
    cfg = SimConfig()
    finals = {a: rollout(cfg, 0, [a] * 60)[0].omega for a in range(4)}
    assert finals[1] > 0 > finals[2]  # up raises hood (+), down lowers (-)
    assert abs(finals[0]) < 1e-9  # free rotation: nothing applied


def test_both_keys_damp_spin():
    cfg = SimConfig()
    w = World(cfg, 0)
    for _ in range(30):
        w.step(1)
    spinning = abs(w.state.omega)
    for _ in range(30):
        w.step(3)
    assert abs(w.state.omega) < spinning * 0.2


def test_free_spin_conserves_angular_momentum_while_airborne():
    cfg = SimConfig()
    w = World(cfg, 0)
    for _ in range(10):
        w.step(1)
    omega = w.state.omega
    for _ in range(10):
        w.step(0)
    assert w.state.y > 1.0, "test premise: body must still be airborne (no floor contact)"
    assert abs(w.state.omega - omega) < 1e-6


def test_fixed_timestep_and_run_end_is_sticky():
    cfg = SimConfig()
    w = World(cfg, 0)
    s = w.step(0)
    assert abs(s.time - cfg.physics.dt) < 1e-15
    w.end_reason = type(w.end_reason)(3)
    frozen = w.step(1)
    assert frozen.step == s.step  # no advance after the run ended
