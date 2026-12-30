"""A crossing inside a survey leg, beside a long parallel run.

The reference is straight and horizontal. The offset runs beside it at a
distance that changes slowly, turns 270 degrees on a 600 m radius and crosses
below it. The last leg of the offset and the reference are both straight and
horizontal, so their least distance is their difference in depth: the oracle
needs no search. With one variance in every direction both separation factors
are then ``(gap - radii - Sm) / (k sqrt(2 var + sigma_pa^2))``.

The stations beside the crossing read higher than those along the parallel
run, so a search that starts at the lowest stations does not look there.
"""
import numpy as np
import pytest

from welleng.clearance import (
    IscwsaClearance, MahalanobisClearance, _closest_on_chords,
)
from welleng.survey import Survey, SurveyHeader

RADIUS, K, SM, SIGMA_PA = 0.10795, 3.5, 0.3, 0.5
TURN_RADIUS, TURN, ALONG = 600.0, 1.5 * np.pi, 2115.0


def _well(md, inc, azi, start):
    md = np.asarray(md, float)
    return Survey(
        md=md, inc=inc, azi=azi, start_nev=start,
        start_xyz=[start[1], start[0], start[2]], radius=RADIUS,
        cov_nev=np.tile(np.eye(3), (md.size, 1, 1)),
        header=SurveyHeader(azi_reference="grid"))


def _pair(spacing, fraction, drop, converge=0.0):
    """Reference and offset, the crossing at ``fraction`` of a reference leg
    of ``spacing`` m, and the true separation factor there. ``converge`` is
    the angle (deg) at which the parallel run closes on the reference."""
    curve = np.hypot(TURN_RADIUS * TURN, drop)
    ends = ALONG + np.array([0.0, curve, curve + 660.0])
    md = np.unique(np.concatenate(
        [np.arange(0.0, ends[-1], 30.0), ends]))  # grid-lint: ok survey stations
    turned = np.clip((md - ALONG) / curve, 0.0, 1.0)
    inc = np.where((turned > 0) & (turned < 1),
                   np.degrees(np.arccos(drop / curve)), 90.0)
    offset = _well(md, inc, np.degrees(TURN * turned) % 360.0,
                   [0.0, 10.0, 1994.0])
    gap = offset.tvd[-1] - 2000.0
    # the reference passes under (0, 0) at the start and, turned by
    # ``converge``, still crosses the last leg, which lies along east
    heading = np.radians(converge)
    along = offset.n[-1] / np.cos(heading)
    first = along - (np.floor(along / spacing) + fraction) * spacing
    md_ref = first + spacing * np.arange(int(5000 / spacing) + 2)
    reference = _well(
        md_ref - first, np.full(md_ref.size, 90.0),
        np.full(md_ref.size, converge),
        [first * np.cos(heading), first * np.sin(heading), 2000.0])
    # it crosses the last leg, which runs west from the end of the turn
    assert offset.e[-1] < along * np.sin(heading) < TURN_RADIUS
    return reference, offset, (
        (abs(gap) - 2 * RADIUS - SM) / (K * np.sqrt(2.0 + SIGMA_PA ** 2)))


@pytest.mark.parametrize("method", [MahalanobisClearance, IscwsaClearance])
@pytest.mark.parametrize("converge", [0.0, 0.1])
@pytest.mark.parametrize("spacing, fraction", [
    (30.0, 0.4), (30.0, 0.5), (30.0, 0.57), (100.0, 0.3), (500.0, 0.05),
    (500.0, 0.17), (500.0, 0.5), (500.0, 0.72)])
def test_a_crossing_inside_a_leg_is_found(method, converge, spacing, fraction):
    for drop in (8.0, 11.0):
        reference, offset, truth = _pair(spacing, fraction, drop, converge)
        found = np.nanmin(method(
            reference, offset, k=K, Sm=SM, sigma_pa=SIGMA_PA).sf)
        assert found == pytest.approx(truth, abs=1e-4)


def test_a_dip_on_each_side_of_a_crossing_is_searched():
    """An uncertainty long in one direction gives the separation rule a dip on
    each side of a crossing. The oracle is the same factor at 0.25 m."""
    reference, offset, _ = _pair(500.0, 0.3, 9.0, 0.1)
    s = np.sqrt(0.5)
    axes = np.array([[s, s, 0.0], [-s, s, 0.0], [0.0, 0.0, 1.0]]).T
    cov = axes @ np.diag([30.0, 0.5, 1.0]) @ axes.T
    for well in (reference, offset):
        well.cov_nev = np.tile(cov, (len(well.md), 1, 1))
    args = dict(k=K, Sm=SM, sigma_pa=SIGMA_PA)
    stations = IscwsaClearance(reference, offset, minimize_sf=False, **args)
    leg = int(np.searchsorted(reference.n, offset.n[-1])) - 1
    length = reference.md[leg + 1] - reference.md[leg]
    x = np.arange(0.25, length, 0.25)  # grid-lint: ok brute-force oracle
    scan = np.array([stations._get_sf_min(np.array([v]), leg, np.array([0.0, length]))
                     for v in x])
    dips = np.flatnonzero((scan[1:-1] < scan[:-2]) & (scan[1:-1] < scan[2:]))
    assert np.sum(scan[1:-1][dips] < 1.5) >= 2
    found = np.nanmin(IscwsaClearance(reference, offset, **args).sf)
    assert found <= scan.min() + 1e-6


def test_closest_points_of_two_segments():
    """Against a dense scan of both segments, parallel ones included."""
    rng = np.random.default_rng(4)
    a0, a1, b0, b1 = rng.normal(size=(4, 60, 3))
    b1[:10] = b0[:10] + 0.7 * (a1[:10] - a0[:10])    # parallel
    b1[10:15] = b0[10:15]                            # no length
    s, t = _closest_on_chords(a0, a1, b0, b1)
    assert np.all((s >= 0) & (s <= 1) & (t >= 0) & (t <= 1))
    f = np.linspace(0.0, 1.0, 201)  # grid-lint: ok brute-force oracle
    for j in range(60):
        got = np.linalg.norm(a0[j] + s[j] * (a1[j] - a0[j])
                             - b0[j] - t[j] * (b1[j] - b0[j]))
        pa = a0[j] + f[:, None] * (a1[j] - a0[j])
        pb = b0[j] + f[:, None] * (b1[j] - b0[j])
        scan = np.linalg.norm(pa[:, None] - pb[None], axis=2).min()
        assert got <= scan + 1e-12
        assert got >= scan - 0.02
