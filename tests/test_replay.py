import pytest

from hillflip.sim.config import SimConfig
from hillflip.sim.determinism import random_actions
from hillflip.sim.replay import Replay, ReplayMismatchError


def test_record_save_load_verify(tmp_path):
    cfg = SimConfig()
    rep = Replay.record(cfg, seed=11, actions=random_actions(11, 400))
    path = tmp_path / "r.json"
    rep.save(path)
    loaded = Replay.load(path)
    assert loaded == rep
    assert loaded.verify(cfg)


def test_replay_refuses_changed_config():
    cfg = SimConfig()
    rep = Replay.record(cfg, seed=1, actions=[0] * 50)
    cfg.physics.gravity += 1.0
    with pytest.raises(ReplayMismatchError):
        rep.replay(cfg)


def test_tampered_actions_fail_verification():
    cfg = SimConfig()
    rep = Replay.record(cfg, seed=1, actions=[0] * 50)
    rep.actions[10] = 2
    assert not rep.verify(cfg)
