"""The pedal separation factor between stations at zero centre-to-centre
distance (coinciding or crossing wellbores).

Below 1e-10 m the separation has no direction. The station separation factor
takes its unit vector as 0 there, so its variance along the separation is 0 and
SF = (D - Rr - Ro - Sm) / (k sigma_pa) (SPE-187073-MS Eq 1 with sigma_s = 0).
The between-station value (``_get_sf_min``) must agree with it, and an overlap
must read negative, never +inf.
"""
import warnings

import numpy as np

from welleng.clearance import IscwsaClearance
from welleng.survey import Survey

SM, SIGMA_PA, K, RADIUS = 0.3, 0.5, 3.5, 0.1


def _survey(md, inc, azi, start_nev=(0.0, 0.0, 0.0)):
    s = Survey(md=md, inc=inc, azi=azi, start_nev=list(start_nev),
               radius=RADIUS, error_model=None)
    s.cov_nev = np.repeat(np.eye(3)[None], len(md), axis=0)
    s.cov_hla = np.repeat(np.eye(3)[None], len(md), axis=0)
    return s


def _clearance(ref, off, sigma_pa=SIGMA_PA):
    with warnings.catch_warnings():
        warnings.simplefilter("ignore")
        return IscwsaClearance(ref, off, minimize_sf=False, Sm=SM,
                               sigma_pa=sigma_pa, k=K)


def _coinciding(sigma_pa=SIGMA_PA):
    md = np.array([0.0, 30.0, 60.0, 90.0])
    return _clearance(_survey(md, np.full(4, 30.0), np.zeros(4)),
                      _survey(md, np.full(4, 30.0), np.zeros(4)), sigma_pa)


def _crossing():
    """Two horizontal wells crossing at reference MD 44 m (14 m into leg 1)."""
    md = np.array([0.0, 30.0, 60.0, 90.0, 120.0])
    ref = _survey(md, np.full(5, 90.0), np.zeros(5))
    off = _survey(md, np.full(5, 90.0), np.full(5, 90.0),
                  start_nev=(44.0, -45.0, 0.0))
    return _clearance(ref, off)


def test_coinciding_interior_equals_station():
    """Coinciding wells: the interior value is the station value, bitwise."""
    c = _coinciding()
    expected = (0.0 - 2 * RADIUS - SM) / (K * SIGMA_PA)
    assert np.allclose(c.sf, expected, rtol=0, atol=1e-15)
    for x in (7.5, 15.0, 22.5):
        assert c._get_sf_min([x], 1, [30.0, 30.0]) == c.sf[1]


def test_coinciding_zero_sigma_pa_is_minus_inf_like_station():
    """With sigma_pa 0 the denominator is 0: both paths give -inf."""
    c = _coinciding(sigma_pa=0.0)
    assert np.all(np.isneginf(c.sf))
    assert np.isneginf(c._get_sf_min([15.0], 1, [30.0, 30.0]))


def test_crossing_point_is_negative_not_inf():
    """At the crossing the value is Eq 1 with sigma_s = 0; beside it the
    separation has a direction and keeps its own sigma_s (1 + 1 along it)."""
    c = _crossing()
    at = c._get_sf_min([14.0], 1, [30.0, 30.0])
    assert at == (0.0 - 2 * RADIUS - SM) / (K * SIGMA_PA)
    beside = c._get_sf_min([14.0 - 1e-8], 1, [30.0, 30.0])
    d = 1e-8
    directional = (d - 2 * RADIUS - SM) / (K * np.sqrt(2.0 + SIGMA_PA ** 2))
    assert abs(beside - directional) < 1e-12
    assert at < beside < 0.0
