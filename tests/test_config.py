import pytest

from hillflip.sim.config import SimConfig


def test_yaml_round_trip(tmp_path):
    cfg = SimConfig()
    path = tmp_path / "c.yaml"
    cfg.save_yaml(path)
    assert SimConfig.load_yaml(path) == cfg


def test_default_yaml_in_repo_is_in_sync():
    from pathlib import Path

    repo_yaml = Path(__file__).parent.parent / "configs" / "default.yaml"
    assert SimConfig.load_yaml(repo_yaml) == SimConfig()


def test_hash_changes_with_any_parameter():
    a = SimConfig()
    b = SimConfig()
    b.torque.up_peak += 1.0
    assert a.hash() != b.hash()
    assert a.hash() == SimConfig().hash()


def test_partial_yaml_uses_defaults_and_coerces_ints():
    cfg = SimConfig.from_dict({"fuel": {"capacity": 80}})
    assert cfg.fuel.capacity == 80.0 and isinstance(cfg.fuel.capacity, float)
    assert cfg.physics == SimConfig().physics


def test_unknown_keys_are_rejected():
    with pytest.raises(ValueError, match="Unknown config key"):
        SimConfig.from_dict({"fuel": {"capcity": 80}})
    with pytest.raises(ValueError, match="Unknown config key"):
        SimConfig.from_dict({"fuell": {}})
