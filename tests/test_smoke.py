import numpy as np
import pytest

from subnav import make_world, simulate


def test_world_is_reproducible():
    from subnav import worlds
    a = make_world(123)
    worlds._W.clear()
    b = make_world(123)
    assert np.array_equal(a["prior"], b["prior"]) and np.array_equal(a["hidden"], b["hidden"])
    assert len(a["hidden"]) == 3


@pytest.mark.parametrize("source", ["prior", "sensed", "true"])
def test_episode_runs(source):
    r = simulate([400_000, 400_001], source=source, noise="low")
    assert r["end"].shape == (2, 2)
    assert not (r["success"] & r["crash"]).any()


def test_net_requires_predictor():
    with pytest.raises(ValueError):
        simulate([1], source="net")
