import numpy as np

from src.transfer.online_estimator import OnlineTransfer, StaticTransfer


def test_online_estimator_attributes_change_to_source():
    e = OnlineTransfer(3, ema=0.5)
    e.update(0, np.array([0.1, 0.2, 0.3]), np.array([0.5, 0.4, 0.2]))
    assert np.allclose(e.matrix()[0], [0.0, 0.2, -0.1])       # diagonal zeroed, first obs set directly
    e.update(0, np.array([0.5, 0.4, 0.2]), np.array([0.6, 0.6, 0.2]))
    assert np.allclose(e.matrix()[0], [0.0, 0.2, -0.05])      # EMA 0.5*old + 0.5*new
    assert e.counts().tolist() == [2, 0, 0] and np.all(e.matrix()[1:] == 0)


def test_online_estimator_ignores_init_eval():
    e = OnlineTransfer(2)
    e.update(-1, np.zeros(2), np.ones(2))
    assert np.all(e.matrix() == 0) and e.counts().sum() == 0


def test_static_transfer_is_frozen():
    m = np.array([[0, 0.3], [-0.1, 0]])
    s = StaticTransfer(m)
    s.update(0, np.zeros(2), np.ones(2))
    assert np.allclose(s.matrix(), m) and s.counts().min() > 100
