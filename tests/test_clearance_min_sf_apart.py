"""``MahalanobisClearance.min_sf_apart``: how close a sidetrack passes the well it
leaves, once the two have parted.

At the kick-off the wells share a hole, so ``min_sf`` is 0 and hides a pass
further down. The value is attained, so it cannot be too low; that it is not too
high is proved by ``clearance_bound.nothing_below`` from the top of the climb out
of the shared hole on.
"""
import json
import warnings

import numpy as np
import pytest
from clearance_bound import nothing_below

from welleng.clearance import MahalanobisClearance
from welleng.survey import Survey, SurveyHeader, slice_survey

HEADER = dict(latitude=60.0, b_total=50000.0, dip=70.0, declination=0.0,
              convergence=0.0, G=9.80665, azi_reference="grid",
              xcl_representation="dia")
RADIUS, KOP, TOL = 0.15, 900.0, 1e-4


def _well(md, inc, azi, radius=RADIUS, **kwargs):
    return Survey(md=md, inc=inc, azi=azi, radius=radius,
                  header=SurveyHeader(name="well", **HEADER),
                  error_model="ISCWSA MWD Rev5.11", **kwargs)


@pytest.fixture(scope="module")
def wells():
    """A well, and a sidetrack from 900 m that turns away and comes back past
    it near 1,900 m."""
    md = np.arange(0.0, 3001.0, 30.0)  # grid-lint: ok survey stations
    parent = _well(md, np.interp(md, [0, 600, 1200, 3000], [0, 0, 30, 30]),
                   np.full(md.size, 40.0))
    inc = np.interp(md, [0, 600, 900, 1100, 1500, 2000, 3000],
                    [0, 0, 15, 26, 31, 29.5, 30])
    azi = np.interp(md, [0, 900, 1200, 1500, 1900, 2200, 3000],
                    [40, 40, 62, 40, 20, 40, 60])
    return parent, _well(md, inc, azi)


def _top(c):
    """MD of the first station past the kick-off that reads lower than the one
    before it is past the top of the climb: the station before it."""
    i = int(np.flatnonzero(c.ref.md > KOP + 60.0)[0])
    sf = c.sf
    while sf[i + 1] >= sf[i]:
        i += 1
    return float(c.ref.md[i])


@pytest.mark.parametrize("case", ["side, from kick-off", "side", "parent",
                                  "side starts at kick-off"])
def test_a_pass_below_the_kick_off_is_reported(wells, case):
    """Whichever well is the reference, and whether or not the sidetrack
    carries the trunk above the kick-off."""
    parent, side = wells
    if case == "side starts at kick-off":
        c = MahalanobisClearance(parent, slice_survey(side, 30, len(side.md) - 1))
    elif case == "parent":
        c = MahalanobisClearance(parent, side)
    else:
        c = MahalanobisClearance(
            side, parent, kop_depth=KOP if "from" in case else -np.inf)
    assert c.min_sf == 0.0
    got = c.min_sf_apart
    assert 0.5 < got < 0.7
    top = _top(c)
    assert nothing_below(c.ref, c.offset, got - TOL, 2 * RADIUS, md_from=top)
    assert not nothing_below(c.ref, c.offset, got + TOL, 2 * RADIUS, md_from=top)


def test_the_iscwsa_sidetrack():
    """Well 10 of the ISCWSA standard set leaves the reference well at 900 m."""
    with open("tests/test_data/clearance_iscwsa_well_data.json") as f:
        data = json.load(f)["wells"]
    pair = []
    for name, radius in (("Reference well", 0.4572), ("10 - well", 0.3048)):
        w = data[name]
        with warnings.catch_warnings():
            warnings.simplefilter("ignore")
            pair.append(_well(w["MD"], w["IncDeg"], w["AziDeg"], radius,
                              n=w["N"], e=w["E"], tvd=w["TVD"]))
    c = MahalanobisClearance(*pair, kop_depth=KOP)
    assert c.min_sf == 0.0
    got = c.min_sf_apart
    top = _top(c)
    assert nothing_below(c.ref, c.offset, got - TOL, 0.762, md_from=top)
    assert not nothing_below(c.ref, c.offset, got + TOL, 0.762, md_from=top)


def test_wells_that_share_no_hole_have_one_minimum(wells):
    """The two values are the same, an overlap further down included."""
    parent, _ = wells
    md = parent.md
    beside = _well(md, parent.inc_deg, np.full(md.size, 40.0),
                   start_nev=[0.0, 12.0, 0.0])
    c = MahalanobisClearance(parent, beside)
    assert 0.0 < c.min_sf == c.min_sf_apart
    vertical = _well(md, np.zeros(md.size), np.zeros(md.size),
                     start_nev=[parent.n[60], parent.e[60], 0.0])
    c = MahalanobisClearance(parent, vertical)
    assert c.min_sf == c.min_sf_apart == 0.0


def test_wells_that_only_part_give_the_factor_at_the_end(wells):
    parent, _ = wells
    md = parent.md
    side = _well(md, np.interp(md, [0, 600, 900, 3000], [0, 0, 15, 0]),
                 np.interp(md, [0, 900, 3000], [40, 40, 200]))
    c = MahalanobisClearance(side, parent, kop_depth=KOP)
    assert np.all(np.diff(c.sf) >= 0.0)
    # sf[-1] is the least over the last leg, so the factor at its end is higher
    assert 1.0 < c.sf[-1] <= c.min_sf_apart < 1.05 * c.sf[-1]


@pytest.mark.parametrize("md, side, parent, kop, top, at", [
    # the uncertainty outgrows the distance on the way to the station at 900 m
    ([0, 300, 600, 900, 1200, 1500],
     ([35.946, 35.946, 34.473, 27.905, 31.863, 36.982],
      [40.0, 40.0, 31.436, 41.734, 34.339, 62.392], 0.1),
     ([35.946, 35.946, 34.101, 31.844, 32.865, 35.485],
      [40.0, 40.0, 42.535, 45.228, 46.029, 45.335], 0.3), 300.0, 839.0, 900.0),
    # least 2 m before the end, where the other well's point reaches its end
    ([0, 300, 500, 700, 900, 1100],
     ([26.128, 26.128, 21.072, 18.207, 20.092, 20.367],
      [40.0, 40.0, 38.236, 40.455, 38.075, 32.883], 0.15),
     ([26.128, 26.128, 19.566, 18.279, 16.697, 20.896],
      [40.0, 40.0, 38.412, 54.705, 26.709, 42.137], 0.1), -np.inf, 1074.0, 1098.0),
    # a fall of 0.0015 before the station at 900 m; nothing as low after it
    ([0, 300, 600, 900, 1200, 1500, 1800, 2100, 2400, 2700],
     ([23.09, 23.09, 19.298, 19.684, 18.415, 18.118, 17.162, 22.604, 26.764, 24.666],
      [40.0, 40.0, 42.856, 45.111, 50.95, 52.591, 58.439, 60.614, 63.077, 70.6], 0.1),
     ([23.09, 23.09, 25.922, 27.045, 34.161, 34.497, 19.885, 10.809, 34.259, 33.447],
      [40.0, 40.0, 28.236, 43.501, 64.476, 39.462, 38.726, 60.94, 47.512, 60.011], 0.1),
     -np.inf, 884.0, 900.0),
])
def test_a_small_fall_while_the_wells_part_is_found(
        md, side, parent, kop, top, at):
    """In long legs the factor can fall a little between two stations, by 0.02,
    0.0013 and 0.0015 here, while the wells still part. The least is past that fall."""
    def well(angles):
        inc, azi, radius = angles
        header = SurveyHeader(
            name="well", **{**HEADER, "xcl_representation": "nev_direct"})
        return Survey(md=np.array(md, float), inc=inc, azi=azi, radius=radius,
                      header=header, error_model="ISCWSA MWD Rev5.11")

    c = MahalanobisClearance(well(side), well(parent), kop_depth=kop)
    got, radii = c.min_sf_apart, side[2] + parent[2]
    assert nothing_below(c.ref, c.offset, got - TOL, radii, md_from=top)
    assert not nothing_below(c.ref, c.offset, got + TOL, radii, md_from=top)
    # the least there is a fall of more than 0.001 from the top
    assert not nothing_below(c.ref, c.offset, got + 1e-3, radii, md_from=at - 5.0)
    assert c.min_sf == 0.0


def test_a_second_overlap_is_not_taken_for_the_shared_hole(wells):
    """A sidetrack that leaves a vertical well north and comes back south in the
    same vertical plane has to cross it, and gives 0."""
    md = wells[0].md
    parent = _well(md, np.zeros(md.size), np.zeros(md.size))
    side = _well(md, np.where(md > KOP, 6.0, 0.0),
                 np.where(md > 1800.0, 180.0, 0.0))
    assert side.n.max() > 50.0 and side.n[-1] < -10.0
    assert np.abs(side.e).max() < 1e-9
    c = MahalanobisClearance(side, parent, kop_depth=KOP)
    assert c.sf[np.argmin(np.abs(c.ref.md - 1800.0))] > 1.0
    assert c.min_sf_apart == 0.0


def test_a_second_overlap_in_the_leg_after_the_climb():
    """With 200 m legs the sidetrack turns back in the leg it is still parting
    in, and crosses the well in the next. No station reads the overlap."""
    md = np.arange(0.0, 2001.0, 200.0)  # grid-lint: ok survey stations
    parent = _well(md, np.zeros(md.size), np.zeros(md.size))
    side = _well(md, np.where(md > 800.0, 4.0, 0.0),
                 np.where(md > 1000.0, 180.0, 0.0))
    at = side.n[md >= 1000.0]
    assert np.all(np.abs(at) > 2 * RADIUS + 0.3) and at[0] > 0.0 > at[-1]
    c = MahalanobisClearance(side, parent, kop_depth=800.0)
    assert c.min_sf_apart == 0.0


def test_a_leg_shorter_than_its_rounded_stations_still_has_a_nearest_point():
    """Rounded positions can put two stations further apart than the leg is
    long. Seen from far off along the leg, its end is still its nearest point."""
    off = Survey(md=[900.0, 930.0], inc=[0.0, 0.0], azi=[0.0, 0.0],
                 n=[0.0, 0.0], e=[0.0, 0.0], tvd=[900.0, 930.01],
                 cov_nev=np.tile(np.eye(3), (2, 1, 1)),
                 header=SurveyHeader(name="well", **HEADER))
    gap, leg, md = MahalanobisClearance._nearest(off)(np.array([0.0, 0.0, 0.0]))
    assert (gap, leg, md) == (900.0, 0, 900.0)
