"""A vertical station keeps the azimuth stated for it.

The azimuth of a vertical hole does not move the well, but the error model's
derivatives contain it (ISCWSA Error Model Definition Rev 5.13 Sec 4.4), so it
has to be the same one on every north, in every survey derived from this one,
and for a model given by name or as a dictionary.

References: ISCWSA's own Rev 4 calculator keeps the stated azimuth
(tests/test_clearance_set_reproduction.py); the vertical-hole weights and their
course lengths are those of the Definition, Sec 11.5 and equations 20, 21, 33
and 34, written out here; and the models with no preferred direction give one
size of uncertainty on every heading.
"""
import json
import re
from pathlib import Path

import numpy as np
import pytest
import yaml

import welleng
from welleng.composition import SurveyComposition, SurveySection
from welleng.connector import (
    Connector, drop_off, extend_to_tvd, interpolate_well,
)
from welleng.error import ERROR_MODELS
from welleng.errors.propagation import propagation_mode
from welleng.node import Node
from welleng.survey import (
    Survey, SurveyHeader, from_connections, get_node, interpolate_md, interpolate_mds,
    interpolate_survey, interpolate_survey_tvd, slice_survey,
)

ERRORS = Path(welleng.__file__).parent / "errors"
JSON_FILES = {p.stem: p for p in sorted((ERRORS / "iscwsa_json").rglob("*.json"))}
#: refused at construction (tests/test_all_registered_models_construct.py)
NOT_EVALUABLE = {"CB_Film_GMS", "CB_Film_GMS_Fl", "CB_Film_GSS",
                 "CB_Film_GSS_Fl"}
BY_BOTH = sorted((set(JSON_FILES) & set(ERROR_MODELS)) - NOT_EVALUABLE)

MD = np.arange(0.0, 1501.0, 100.0)  # grid-lint: ok survey stations
PATHS = {
    "build": np.interp(MD, [0.0, 600.0, 1500.0], [0.0, 0.0, 60.0]),
    "vertical": np.zeros(len(MD)),
    "back to vertical": np.interp(
        MD, [0.0, 300.0, 700.0, 1200.0, 1500.0], [0.0, 0.0, 30.0, 0.0, 0.0]),
}
CONVERGENCE, DECLINATION = 1.5, 5.0
OFF_TRUE = {"true": 0.0, "grid": CONVERGENCE, "magnetic": DECLINATION}


def _header(ref="true", **kwargs):
    return SurveyHeader(
        b_total=55_000.0, dip=74.0, declination=DECLINATION,
        convergence=CONVERGENCE, azi_reference=ref, latitude=54.0,
        longitude=0.0, G=9.80665, **kwargs)


def _short_name(model):
    return "" if model is None else model["metadata"]["short_name"]


def _well(model=None, path="build", azi=60.0, ref="true", **kwargs):
    inc = PATHS[path]
    name = model if isinstance(model, str) else _short_name(model)
    if "INC" in name.upper():            # limited to a near-vertical hole
        inc = inc * 4.0 / max(inc.max(), 4.0)
    return Survey(md=MD, inc=inc, azi=np.full(len(MD), azi - OFF_TRUE[ref]),
                  deg=True, header=_header(ref, **kwargs), error_model=model)


def _json(name):
    return json.loads(JSON_FILES[name].read_text())


@pytest.mark.parametrize("ref", sorted(OFF_TRUE))
def test_the_stated_azimuth_is_kept_on_every_north(ref):
    s = _well(ref=ref)
    np.testing.assert_allclose(np.degrees(s.azi_true_rad), 60.0)
    np.testing.assert_allclose(s.azi_grid_deg, 60.0 - CONVERGENCE)


@pytest.mark.parametrize("ref", sorted(OFF_TRUE))
@pytest.mark.parametrize("path", sorted(PATHS))
def test_every_derived_survey_and_node_keeps_it(path, ref):
    s = _well(path=path, ref=ref)
    want = np.radians(60.0 - CONVERGENCE)
    q = np.array([50.0, 250.0, 1450.0])
    derived = {
        "interpolate_mds": interpolate_mds(s, q),
        "interpolate_survey": interpolate_survey(s, step=30.0),
        "interpolate_survey_tvd": interpolate_survey_tvd(s, step=70.0),
        "slice_survey": slice_survey(s, 1, 4),
        "maximum_curvature": s.maximum_curvature(dls_noise=0.0),
    }
    for name, d in derived.items():
        np.testing.assert_allclose(d.azi_grid_rad, want, atol=1e-9, err_msg=name)
    for md in q:
        np.testing.assert_allclose(interpolate_md(s, md).azi_grid_rad, want)
        np.testing.assert_allclose(s.interpolate_md(md).azi_rad, want)
        i = int(np.searchsorted(MD, md)) - 1
        np.testing.assert_allclose(s._leg_inc_azi(i, md - MD[i])[1], want)
    np.testing.assert_allclose(s.interpolate(MD, angles=True)[2], want)
    np.testing.assert_allclose(s.inc_azi_at(MD)[1], want)
    np.testing.assert_allclose(get_node(s, 1).azi_rad, want)


def test_projections_from_vertical_keep_it():
    s = _well(path="vertical", ref="true")
    want = np.radians(60.0 - CONVERGENCE)
    held = s.project_to_bit(30.0, dls=0.0)
    np.testing.assert_allclose(held.azi_rad, want)
    # one that builds has the azimuth it builds to; toolface is from north
    built = s.project_to_bit(30.0, dls=3.0, toolface=np.radians(20.0))
    np.testing.assert_allclose(built.azi_deg, 20.0)
    for delta_md in (None, 20.0):
        target = Node(pos=s.pos_nev[-1] + [0.0, 300.0, 900.0])
        path = s.project_to_target(target, delta_md=delta_md, dls=0.0, step=10.0)
        vertical = path.inc_rad < 1e-9
        assert vertical[0]
        assert vertical.sum() == (1 if delta_md is None else 3)
        np.testing.assert_allclose(path.azi_grid_rad[vertical], want)
        np.testing.assert_allclose(path.azi_grid_deg[~vertical], 90.0)


def test_a_projected_station_has_the_uncertainty_of_the_surveyed_one():
    s = _well("BLIND", path="vertical", ref="grid")
    held = s.project_to_bit(30.0, dls=0.0)
    one, two = (
        Survey(md=np.r_[MD, held.md], inc=np.r_[PATHS["vertical"], held.inc_deg],
               azi=np.r_[s.azi_grid_deg, azi], header=s.header,
               error_model="BLIND").cov_nev[-1]
        for azi in (held.azi_deg, 60.0 - CONVERGENCE))
    np.testing.assert_allclose(one, two, rtol=1e-12)


def test_connections_keep_the_azimuth_stated_for_a_vertical_end():
    """Drawn with the points of a section between its two ends."""
    top = Node(pos=[0.0, 0.0, 0.0], md=0.0, inc=0.0, azi=70.0)
    down = Connector(node1=top, node2=Node(pos=[0.0, 0.0, 100.0]))
    assert down.node_end.azi_deg == pytest.approx(70.0)
    s = from_connections([down], step=30.0)
    np.testing.assert_allclose(s.azi_grid_deg, 70.0)
    # an end with its own
    turned = Connector(node1=top, node2=Node(inc=0.0, azi=200.0, md=100.0))
    s = from_connections([turned], step=30.0)
    np.testing.assert_allclose(s.azi_grid_deg, [70.0, 70.0, 70.0, 70.0, 200.0])
    # none stated in a well that is vertical all the way: 0
    bare = Connector(pos1=[0.0, 0.0, 0.0], vec1=[0.0, 0.0, 1.0], md2=100.0)
    assert bare.node_end.azi_deg == 0.0
    # angles in degrees and in radians
    for degrees, turn in ((True, 1.0), (False, np.pi / 180.0)):
        c = Connector(pos1=[0.0, 0.0, 0.0], inc1=0.0, azi1=40.0 * turn,
                      inc2=0.0, azi2=50.0 * turn, md2=90.0, degrees=degrees)
        assert c.node_start.azi_deg == pytest.approx(40.0)
        assert c.node_end.azi_deg == pytest.approx(50.0)


def test_a_drop_to_vertical_without_an_azimuth_continues_the_one_above():
    node = Node(pos=[0.0, 0.0, 3000.0], md=4000.0, inc=30.0, azi=135.0)
    dropped = extend_to_tvd(target_tvd=3800.0, node=node, target_inc=0.0, dls=3.0)
    s = from_connections(dropped, step=30.0)
    np.testing.assert_allclose(s.azi_grid_deg, 135.0, atol=1e-3)
    # from a node given by its vector
    by_vector = Node(pos=[0.0, 0.0, 3000.0], md=4000.0, vec=node.vec_nev)
    assert drop_off(0.0, 3.0, node=by_vector)[-1].azi_deg == pytest.approx(135.0)
    # by way of a hold on another azimuth
    c = Connector(node1=Node(pos=[0.0, 0.0, 0.0], md=0.0, inc=0.0, azi=10.0),
                  node2=Node(pos=[0.0, 800.0, 2500.0], vec=[0.0, 0.0, 1.0]))
    assert c.method == "curve_hold_curve"
    assert c.node_end.azi_deg == pytest.approx(90.0)
    s = from_connections([c], step=30.0)
    assert s.azi_grid_deg[0] == pytest.approx(10.0)
    np.testing.assert_allclose(s.azi_grid_deg[1:], 90.0, atol=1e-6)


@pytest.mark.parametrize("azi", [0.0, 90.0, 180.0, 215.0])
@pytest.mark.parametrize("step", [None, 30.0])
def test_a_planned_well_with_none_stated_has_that_of_its_build(azi, step):
    a = np.radians(azi)
    hold = Connector(pos1=[0.0, 0.0, 0.0], vec1=[0.0, 0.0, 1.0], md2=1500.0)
    build = Connector(node1=hold.node_end, node2=Node(
        pos=[900.0 * np.cos(a), 900.0 * np.sin(a), 2600.0]))
    s = from_connections([hold, build], step=step)
    assert (s.inc_rad[s.md <= 1500.0] == 0.0).all()
    # an azimuth of 0 and one of 360 degrees are the same
    np.testing.assert_allclose(
        (s.azi_grid_deg - azi + 180.0) % 360.0, 180.0, atol=1e-6)
    # one that is stated stands
    top = Node(pos=[0.0, 0.0, 0.0], md=0.0, inc=0.0, azi=33.0)
    hold = Connector(node1=top, node2=Node(pos=[0.0, 0.0, 1500.0]))
    build = Connector(node1=hold.node_end, node2=Node(pos=build.node_end.pos_nev))
    s = from_connections([hold, build], step=step)
    np.testing.assert_allclose(s.azi_grid_deg[s.md <= 1500.0], 33.0)


def test_the_size_of_a_planned_well_does_not_depend_on_its_heading():
    size = []
    for a in np.radians([0.0, 90.0, 180.0, 215.0]):
        hold = Connector(pos1=[0.0, 0.0, 0.0], vec1=[0.0, 0.0, 1.0], md2=1500.0)
        build = Connector(node1=hold.node_end, node2=Node(
            pos=[900.0 * np.cos(a), 900.0 * np.sin(a), 2600.0]))
        s = from_connections([hold, build], step=30.0,
                             survey_header=_header("grid"), error_model="BLIND")
        size.append(np.linalg.eigvalsh(s.cov_nev[-1])[-1])
    np.testing.assert_allclose(size, size[0], rtol=1e-6)


@pytest.mark.parametrize("target_inc", [None, 0.0])
def test_a_vertical_section_with_none_stated_passes_none_on(target_inc):
    """However the vertical part of a planned well is made."""
    top = extend_to_tvd(1500.0, target_inc=target_inc)
    assert top[-1].node_end.pos_nev[2] == pytest.approx(1500.0)
    build = Connector(node1=top[-1].node_end,
                      node2=Node(pos=[-900.0, 0.0, 2600.0]))
    s = from_connections([*top, build], step=30.0)
    np.testing.assert_allclose(s.azi_grid_deg, 180.0, atol=1e-6)
    # the same from drop_off
    end = drop_off(0.0, 3.0, delta_md=1500.0)[-1]
    build = Connector(node1=end, node2=Node(pos=[-900.0, 0.0, 2600.0]))
    s = from_connections([build], step=30.0)
    np.testing.assert_allclose(s.azi_grid_deg, 180.0, atol=1e-6)


@pytest.mark.parametrize("pos1", [None, [0.0, 0.0, 1500.0001]])
def test_sections_joined_by_measured_depth_are_one_well(pos1):
    """``pos1`` left at its default, or a little off the end above."""
    hold = Connector(vec1=[0.0, 0.0, 1.0], md2=1500.0)
    where = {} if pos1 is None else {"pos1": pos1}
    build = Connector(vec1=[0.0, 0.0, 1.0], md1=1500.0, inc2=60.0, azi2=180.0,
                      md2=3000.0, **where)
    s = from_connections([hold, build], step=30.0)
    assert (s.inc_rad[s.md <= 1500.0] == 0.0).all()
    np.testing.assert_allclose(s.azi_grid_deg, 180.0, atol=1e-6)


def test_a_second_curve_through_vertical_has_there_the_azimuth_above(monkeypatch):
    """A turn from azimuth 0 to 90 degrees, 300 m of hold at 30 degrees, then
    over vertical to 30 degrees on the other side."""
    radius = 30.0 / np.radians(3.0)
    start = Node(pos=[0.0, 0.0, 0.0], md=0.0, inc=10.0, azi=0.0)
    first = Connector(node1=start, node2=Node(inc=30.0, azi=90.0), dls_design=3.0)
    end = np.array(first.node_end.pos_nev) + 300.0 * np.array(first.node_end.vec_nev)
    # with a point of the 100 m steps at vertical, 600 m below the first curve
    top = Node(pos=[0.0, 0.0, 0.0], md=100.0 - first.md_target % 100.0,
               inc=10.0, azi=0.0)
    c = Connector(node1=top, node2=Node(
        pos=end + [0.0, 0.0, 2.0 * radius * np.sin(np.radians(30.0))],
        inc=30.0, azi=270.0), dls_design=3.0)
    assert c.method == "curve_hold_curve"
    assert c.md_target == pytest.approx(top.md + first.md_target + 900.0, abs=1e-3)
    # the solver meets the vertical within a rounding
    monkeypatch.setattr("welleng.connector.VERTICAL_TOL", 1e-6)
    data = interpolate_well([c], step=100.0)
    inc = np.concatenate([d["inc"] for d in data])
    azi = np.degrees(np.concatenate([d["azi"] for d in data]))
    at = int(np.argmin(inc))
    assert inc[at] < 1e-6
    assert azi[at] == pytest.approx(90.0, abs=1e-3)


def test_wells_that_do_not_join_share_no_azimuth():
    one = Connector(node1=Node(pos=[0.0, 0.0, 0.0], md=0.0, inc=20.0, azi=77.0),
                    md2=300.0)
    two = Connector(pos1=[50.0, 0.0, 0.0], vec1=[0.0, 0.0, 1.0], md2=300.0)
    first, second = interpolate_well([one], 30.0), interpolate_well([two], 30.0)
    both = interpolate_well([one, two], 30.0)
    for alone, together in zip([*first, *second], both, strict=True):
        np.testing.assert_array_equal(alone["azi"], together["azi"])


def test_a_curve_through_vertical_has_there_the_azimuth_above_it():
    c = Connector(node1=Node(pos=[0.0, 0.0, 0.0], md=0.0, inc=6.0, azi=40.0),
                  node2=Node(md=120.0, inc=6.0, azi=220.0), dls_design=3.0)
    s = from_connections([c], step=30.0)
    np.testing.assert_allclose(np.degrees(s.inc_rad), [6, 3, 0, 3, 6], atol=1e-6)
    assert np.sin(s.inc_rad[2]) < 1e-12
    want = [40.0, 40.0, 40.0, 220.0, 220.0]
    np.testing.assert_allclose(s.azi_grid_deg, want, atol=1e-6)


def test_a_vertical_point_takes_its_own_station_or_the_one_above():
    s = Survey(md=[0.0, 100.0, 200.0, 300.0], inc=[0.0, 0.0, 0.0, 10.0],
               azi=[10.0, 20.0, 350.0, 40.0], header=_header("grid"))
    q = [0.0, 50.0, 100.0, 101.0, 200.0, 201.0, 300.0]
    want = [10.0, 10.0, 20.0, 20.0, 350.0, 40.0, 40.0]
    np.testing.assert_allclose(np.degrees(s.inc_azi_at(q)[1]), want)
    np.testing.assert_allclose(
        np.degrees(s.interpolate(q, angles=True)[2]), want)


def test_a_node_keeps_a_stated_azimuth_only_where_it_is_vertical():
    assert Node(inc=0.0, azi=70.0).azi_deg == pytest.approx(70.0)
    assert Node(vec=[0.0, 0.0, 1.0]).azi_deg == 0.0
    # elsewhere the vector says it
    assert Node(vec=[1.0, 0.0, 1.0], azi=70.0).azi_deg == pytest.approx(0.0)


@pytest.mark.parametrize("how", ["name", "dict"])
@pytest.mark.parametrize("path", sorted(PATHS))
def test_the_covariance_is_one_on_three_norths_and_composed(path, how):
    for name in ("MWD+SRGM", "MWD+IFR1+SAG+MS", "GYRO-MWD", "BLIND", "UNKNOWN"):
        model = name if how == "name" else _json(name)
        s = _well(model, path)
        for ref in ("grid", "magnetic"):
            np.testing.assert_allclose(
                _well(model, path, ref=ref).cov_nev, s.cov_nev,
                atol=1e-9 * np.abs(s.cov_nev).max(), err_msg=name)
        composed = SurveyComposition([SurveySection(
            md=MD, inc=PATHS[path], azi=np.full(len(MD), 60.0), deg=True,
            header=_header(), error_model=model, tool_id="a")]).survey()
        np.testing.assert_allclose(
            composed.cov_nev, s.cov_nev,
            atol=1e-9 * np.abs(s.cov_nev).max(), err_msg=name)
        for k in (3, 14):        # the interior meets its stations
            for e in (-1e-6, 1e-6):
                np.testing.assert_allclose(
                    s.err.cov_nev_at(MD[k] + e), s.cov_nev[k],
                    atol=1e-4 * np.abs(s.cov_nev[k]).max(), err_msg=name)


@pytest.mark.parametrize("allowance", [None, True, False, "uncorrelated"])
@pytest.mark.parametrize("name", BY_BOTH)
def test_a_model_by_name_is_the_model_as_a_dictionary(name, allowance):
    for path in PATHS:
        a, b = (_well(m, path, first_station_allowance=allowance).cov_nev
                for m in (name, _json(name)))
        np.testing.assert_allclose(a, b, atol=1e-6 * np.abs(b).max(),
                                   err_msg=path)


@pytest.mark.parametrize("path", sorted(PATHS))
@pytest.mark.parametrize("name", ["BLIND", "BLIND+TREND", "UNKNOWN"])
def test_a_model_without_a_direction_has_one_size_on_every_heading(name, path):
    size = [np.trace(_well(_json(name), path, azi=a).cov_nev[-1])
            for a in (0.0, 45.0, 60.0, 90.0, 200.0)]
    np.testing.assert_allclose(size, size[0], rtol=1e-9)


@pytest.mark.parametrize("allowance", [True, False])
@pytest.mark.parametrize("how", ["name", "dict"])
def test_the_vertical_weights_are_the_definitions(how, allowance):
    """A vertical well: one source's vector at the last station, if it were the
    same at every station, is its weight times a course length. Equations 20 and
    21 summed as in equation 27 leave out half the first leg; equations 33 and
    34 put it back, so the slot allowance gives the whole depth."""
    a = np.radians(60.0)
    course = MD[-1] if allowance else MD[-1] - 0.5 * MD[1]
    cone = np.array([-np.sin(a), np.cos(a), 0.0])
    magnitude = {"ABXY-TI2S": 0.004, "CNA": 0.35, "XYM3E": np.radians(0.3),
                 "XYM4E": np.radians(0.3)}
    weight = {"ABXY-TI2S": cone / 9.80665, "CNA": cone,
              "XYM3E": np.array([1.0, 0.0, 0.0]),
              "XYM4E": np.array([0.0, 1.0, 0.0])}
    seen = set()
    for name in ("MWD+SRGM", "BLIND"):
        model = name if how == "name" else _json(name)
        s = Survey(
            md=MD, inc=np.zeros(len(MD)), azi=np.full(len(MD), 60.0),
            header=SurveyHeader(
                b_total=55_000.0, dip=74.0, declination=0.0, convergence=0.0,
                azi_reference="true", latitude=54.0, longitude=0.0, G=9.80665,
                first_station_allowance=allowance), error_model=model)
        for code, e in s.err.errors.errors.items():
            if code in weight:
                seen.add(code)
                got = (np.asarray(e.e_NEV)[1:-1].sum(axis=0)
                       + np.asarray(e.e_NEV_star)[-1])
                np.testing.assert_allclose(
                    got, weight[code] * magnitude[code] * course,
                    rtol=1e-6, atol=1e-9, err_msg=code)
    assert seen == set(weight)


def test_the_revision_of_the_framework_decides_the_slot_allowance():
    """BLIND is Revision 1 of an ISCWSA Rev 5 model."""
    model = _json("BLIND")
    assert model["metadata"]["revision_number"] == 1
    assert _well(model).err._first_station_allowance
    assert _well("BLIND").err._first_station_allowance


def test_toolface_from_vertical():
    """The toolface of a vertical station is the grid azimuth it builds to,
    whatever azimuth is stated there."""
    md, inc = [0.0, 30.0, 60.0, 90.0], [0.0, 0.0, 3.0, 6.0]
    for stated in (0.0, 90.0, 200.0):
        s = Survey(md=md, inc=inc, azi=[stated, stated, 90.0, 90.0],
                   header=_header("grid"))
        assert np.degrees(s.toolface[1]) == pytest.approx(90.0)


@pytest.mark.parametrize("inc, azi", [
    ([0.0, 3.0, 6.0, 6.0, 6.0], [90.0, 90.0, 90.0, 120.0, 150.0]),
    ([6.0, 3.0, 0.0, 0.0, 0.0], [90.0] * 5),
    ([20.0, 25.0, 25.0, 22.0, 30.0], [350.0, 10.0, 10.0, 40.0, 40.0]),
])
def test_build_and_turn_rate_are_those_of_the_leg_into_the_station(inc, azi):
    """Against the change of attitude over the last millimetre of the leg."""
    md = np.array([0.0, 30.0, 60.0, 90.0, 120.0])
    s = Survey(md=md, inc=inc, azi=azi, header=_header("grid"))
    step = 1e-3
    (i1, a1), (i2, a2) = s.inc_azi_at(md[1:] - step), s.inc_azi_at(md[1:] - 2 * step)
    build = np.degrees(np.abs(i1 - i2)) / step * 30.0
    turn = np.degrees(np.abs((a1 - a2 + np.pi) % (2 * np.pi) - np.pi)) / step * 30.0
    np.testing.assert_allclose(s.build_rate[1:], build, atol=2e-3)
    deviated = np.asarray(inc[1:]) > 0.0
    assert np.isnan(s.turn_rate[1:][~deviated]).all()
    np.testing.assert_allclose(s.turn_rate[1:][deviated], turn[deviated], atol=2e-3)


@pytest.mark.parametrize("azi", [40.0, 90.0, 270.0])
def test_sections_from_vertical_do_not_depend_on_the_stated_azimuth(azi):
    """The toolface of the exported turn points, signed as before."""
    md = np.arange(0.0, 901.0, 30.0)  # grid-lint: ok survey stations
    inc = np.clip((md - 300.0) / 10.0, 0.0, None)
    faces = []
    for stated in (0.0, azi):
        s = Survey(md=md, inc=inc, azi=np.where(inc == 0.0, stated, azi),
                   header=_header("grid"))
        faces.append([p.toolface for p in s._get_sections()])
    np.testing.assert_allclose(faces[0], faces[1], atol=1e-9)
    assert (azi + 180.0) % 360.0 - 180.0 in np.round(faces[0], 9)


@pytest.mark.parametrize("name", ["MWD+SRGM", "BLIND", "GYRO-MWD"])
def test_one_tool_split_in_vertical_hole_is_one_run(name):
    """Two sections of one tool, tied together at a vertical station."""
    inc, azi = PATHS["build"], np.full(len(MD), 60.0)
    parts = [SurveySection(md=MD[p], inc=inc[p], azi=azi[p], deg=True,
                           header=_header(), error_model=name, tool_id="a")
             for p in (slice(0, 5), slice(4, None))]
    split = SurveyComposition(parts).survey().cov_nev
    whole = _well(name).cov_nev
    np.testing.assert_allclose(split, whole, atol=1e-9 * np.abs(whole).max())


def test_rev5_terms_propagate_as_iscwsa_lists_them():
    """Every term of ``ISCWSA MWD Rev5.11`` against the propagation mode in
    ISCWSA's diagnostic file for its third example well. The file marks some of
    the reference-field terms global and the uncorrelated ones well by well."""
    text = Path("tests/test_data/iscwsa_diagnostics_3.dat").read_text()
    listed = {}
    for line in text.splitlines():
        m = re.match(r"(\S+)\s+\d+\s+\S+\s+\S+\s+"
                     r"(Random|Systematic|WellByWell|Global)\s", line)
        if m:
            mode = m.group(2)
            listed[m.group(1)] = "well" if mode == "WellByWell" else mode.lower()
    codes = yaml.safe_load(
        (ERRORS / "tool_codes" / "ISCWSA MWD Rev5.11.yaml").read_text())["codes"]
    both = set(codes) & set(listed)
    assert {"DEC-U", "DBH-U", "DEC-OS", "DBH-OS", "DSTG"} <= both
    for code in both:
        assert propagation_mode(codes[code]["propagation"], code) == listed[code], code
    assert listed["DEC-U"] == listed["DBH-U"] == "well"
