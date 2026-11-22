from hillflip.sim.state import Action, EndReason, SimState, keys_to_action


def test_keys_to_action_covers_all_four_states():
    assert keys_to_action(False, False) == Action.NONE
    assert keys_to_action(True, False) == Action.UP
    assert keys_to_action(False, True) == Action.DOWN
    assert keys_to_action(True, True) == Action.BOTH


def test_state_bytes_are_exact_and_sensitive():
    a = SimState(1, 0.1, 1.0, 2.0, 0.3, 4.0, 5.0, 6.0, 90.0, 1.0)
    b = SimState(1, 0.1, 1.0, 2.0, 0.3, 4.0, 5.0, 6.0, 90.0, 1.0)
    c = SimState(1, 0.1, 1.0, 2.0, 0.3, 4.0, 5.0, 6.0 + 1e-15, 90.0, 1.0)
    assert a.digest() == b.digest()
    assert a.digest() != c.digest()
    assert not a.done and SimState(*[0] * 10, end_reason=EndReason.STALL).done
