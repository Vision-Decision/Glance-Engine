"""Model-free checks of the set-level rules: conformal ranks and their parameter bounds."""

import numpy as np
import pytest

from scan import setlevel as SL


def test_conformal_quantile_ranks():
    cal = [4.0, 1.0, 3.0, 2.0]
    assert SL.conformal_quantile(cal, 0.5) == 3.0  # ceil(5 * 0.5) = 3rd smallest
    assert SL.conformal_quantile(cal, 0.1) == float("inf")  # rank 5 > n: too few calibration points
    assert SL.conformal_quantile([], 0.5) == float("inf")


@pytest.mark.parametrize("alpha", [0.0, 1.0, 1.5, -0.2, float("nan")])
def test_conformal_quantile_rejects_alpha_outside_unit_interval(alpha):
    with pytest.raises(ValueError, match="alpha"):
        SL.conformal_quantile([1.0, 2.0, 3.0, 4.0], alpha)


def test_max_stat_rejects_invalid_alpha_at_fit():
    scans = [np.array([-3.0, -2.0])] * 20
    assert SL.MaxStat(0.1).fit(scans).alarm(np.array([0.0, -5.0]))
    with pytest.raises(ValueError, match="alpha"):
        SL.MaxStat(1.0).fit(scans)
    with pytest.raises(ValueError, match="alpha"):
        SL.FirstOccurrence(2.0).fit(scans, [None] * len(scans))
