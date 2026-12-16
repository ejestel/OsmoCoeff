"""The maximum-likelihood minimizer: valleys where B and the alphas compensate each other, and several minima."""
import numpy as np
import pytest


def valley(q):
    """Minimum 0 at (2, 0.1, -0.001); a change of q0 is mostly compensated by q1 and q2."""
    d = q[0] - 2.0
    return 5e4 * (q[1] - 0.1 + 0.05 * d) ** 2 + 5e5 * (q[2] + 0.001 - 0.01 * d) ** 2 + 3.0 * d ** 2


@pytest.mark.parametrize("start", [(1.25, 0.17, -0.02), (-1.0, 0.3, 0.0), (5.0, 0.0, 0.05)])
def test_reaches_the_bottom_of_a_valley(hp_mod, start):
    x, value, _n, converged = hp_mod.minimize_restarted(valley, [start], [0.4, 0.05, 0.02])
    assert converged and value < 0.02
    assert x[0] == pytest.approx(2.0, abs=0.1)


def test_best_of_several_starts_is_kept(hp_mod):
    def two_wells(q):
        return min((q[0] + 3) ** 2 + 1.0, (q[0] - 3) ** 2) + q[1] ** 2
    x, value, _n, converged = hp_mod.minimize_restarted(two_wells, [(-3.0, 0.0), (2.0, 0.0)], [0.2, 0.2])
    assert converged and value < 0.01 and x[0] == pytest.approx(3.0, abs=0.1)
