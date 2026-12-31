"""The COMPASS variables that depend on the survey run or the station above
(``dmd``, ``smd``, ``din``, ``daz``), and matching error sources by name."""

import json
import os
import warnings

import numpy as np
import pytest

from welleng.composition import SurveyComposition, SurveySection
from welleng.conditioning import source_vectors
from welleng.errors.edm_ipm import (
    ipm_to_error_model,
    tool_from_ipm_model,
)
from welleng.errors.propagation import source_keys
from welleng.exchange.ipm import loads_ipm
from welleng.survey import Survey, SurveyHeader

COMPASS_RUN = os.path.join(os.path.dirname(__file__), "test_data",
                           "volve_gyro_run_compass_covariance.json")
RAD = np.pi / 180.0


def _header():
    return SurveyHeader(latitude=60.0, longitude=2.0, b_total=50000.0, dip=70.0,
                        declination=0.0, convergence=0.0, azi_reference="true")


def _model(*rows):
    """A tool model from ``.ipm`` rows: name, vector, tie-on, unit, value, formula."""
    text = "#ShortName:TEST\n#Name\tVector\tTie-On\tUnit\tValue\tFormula\n"
    text += "".join("\t".join(map(str, r)) + "\n" for r in rows)
    return ipm_to_error_model(tool_from_ipm_model(loads_ipm(text)))


def _survey(model, md, inc, azi):
    with warnings.catch_warnings():
        warnings.filterwarnings("error", message=".*ZERO.*")   # no term left out
        return Survey(md=md, inc=inc, azi=azi, header=_header(), error_model=model)


def _weights(row, md, inc, azi):
    """The term's (depth, inclination, azimuth) errors at each station."""
    s = _survey(_model(row), md, inc, azi)
    return s.err.errors.errors[row[0]].e_DIA


def test_dmd_reproduces_the_covariance_compass_stored():
    """Volve 15/9-19, inertial run 84 to 3481 m, whose azimuth random walk is
    ``sqrt(abs(dmd-dinit)/cspeed)``. Reference: the station covariances COMPASS
    stored in the export. Sideways sigma from 800 m down, where that term
    counts: within 0.2 %. Counted from the station above it is 0.8 % low."""
    with open(COMPASS_RUN) as f:
        run = json.load(f)
    md = np.array(run["md_ft"]) * 0.3048
    cov = np.array(run["cov_ft2"]) * 0.3048 ** 2
    header = SurveyHeader(
        latitude=58.43590, longitude=1.92974, b_total=50090.427, dip=71.5861,
        declination=-3.57085, convergence=-0.911979, azi_reference="grid")
    s = Survey(md=md, inc=run["inc_deg"], azi=run["azi_deg"], header=header,
               error_model=run["error_model"])
    side = np.stack([-np.sin(s.azi_grid_rad), np.cos(s.azi_grid_rad)], axis=1)
    got = np.einsum("ni,nij,nj->n", side, s.cov_nev[:, :2, :2], side)
    east, cross, north = cov.T
    want = (side[:, 0] ** 2 * north + side[:, 1] ** 2 * east
            + 2.0 * side[:, 0] * side[:, 1] * cross)
    deep = md > 800.0
    ratio = np.sqrt(got[deep] / want[deep])
    assert np.abs(ratio - 1.0).max() < 2e-3, (ratio.min(), ratio.max())


def test_smd_din_daz_and_dtr_by_hand():
    """Codling, XCL Technical Supplement, p. 3: ``smd`` is the course from the
    station above in feet (``tort`` 0.00018 is rad/ft), ``din`` and ``daz`` the
    changes over it, ``daz`` the short way round and 0 beside a vertical
    station. The station the survey starts from has no course."""
    md = [0.0, 30.48, 60.96, 121.92]
    inc, azi = [0.0, 2.0, 5.0, 4.0], [0.0, 359.0, 1.0, 358.0]
    w = _weights(("t", "i", "s", "-", 1.0, "0.00018*smd"), md, inc, azi)
    np.testing.assert_allclose(w[:, 1], [0.0, 0.018, 0.018, 0.036], atol=1e-12)
    w = _weights(("t", "i", "s", "-", 1.0, "din"), md, inc, azi)
    np.testing.assert_allclose(w[:, 1], np.array([0, 2, 3, -1]) * RAD, atol=1e-12)
    w = _weights(("t", "a", "s", "-", 1.0, "daz"), md, inc, azi)
    np.testing.assert_allclose(w[:, 2], np.array([0, 0, 2, -3]) * RAD, atol=1e-12)
    w = _weights(
        ("t", "i", "s", "-", 1.0, "max(abs(din),0.00018*smd)*dtr"), md, inc, azi)
    np.testing.assert_allclose(
        w[:, 1], np.array([0.0, 2 * RAD, 3 * RAD, 0.036]) * RAD, atol=1e-12)


def test_a_formula_that_divides_by_the_course_is_zero_at_the_first_station():
    s = _survey(_model(("k", "n", "n", "-", 1.0, "sqrt(100/smd)"),
                       ("t", "i", "r", "d", 0.1, "k")),
                [0.0, 30.0, 60.0], [5.0, 6.0, 7.0], [40.0, 40.0, 40.0])
    assert np.isfinite(s.cov_nev).all() and s.cov_nev[-1, 2, 2] > 0.0


MD = np.arange(0.0, 3001.0, 30.0)  # grid-lint: ok survey stations of the test well
INC = np.interp(MD, [0, 600, 1500], [0, 0, 80])
AZI = np.full(len(MD), 60.0)


def _sections(models, ties=("a", "b"), at=50):
    return [SurveySection(md=MD[a:b], inc=INC[a:b], azi=AZI[a:b], header=_header(),
                          error_model=m, tool_id=t)
            for (a, b), m, t in zip(((0, at + 1), (at, len(MD))), models, ties)]


def test_dmd_starts_again_at_each_run_of_a_composition():
    """Reference: the second run's own survey, from its tie-on, for a term that
    is not shared across it. The same tool in two runs restarts too, and one
    run cut into two sections of one tool does not."""
    model = _model(("walk", "a", "s", "d", 0.1, "sqrt(dmd)"))
    with warnings.catch_warnings():
        warnings.filterwarnings("error", message=".*ZERO.*")
        two = SurveyComposition(_sections((model, model))).survey()
        one = SurveyComposition(_sections((model, model), ("a", "a"))).survey()
    whole = _survey(model, MD, INC, AZI)
    first = _survey(model, MD[:52], INC[:52], AZI[:52])
    second = _survey(model, MD[50:], INC[50:], AZI[50:])
    np.testing.assert_allclose(one.cov_nev, whole.cov_nev, rtol=1e-9, atol=1e-12)
    # what the first run carries through its tie: both halves of station 50
    v = first.err.errors.errors["walk"].e_NEV[:51].sum(axis=0)
    want = np.outer(v, v) + second.cov_nev[-1]
    np.testing.assert_allclose(two.cov_nev[-1], want, rtol=1e-9, atol=1e-12)
    assert np.trace(two.cov_nev[-1]) < 0.9 * np.trace(whole.cov_nev[-1])


@pytest.mark.parametrize("tie", ["g", "w", "r"])
def test_dmd_restarts_where_one_realisation_runs_through_both_runs(tie):
    """Two runs of one tool share a global, well or random term. By hand: each
    station's own weight, with ``dmd`` from its own run's tie-on, equals a
    composition whose second run writes that depth out."""
    a = _model(("walk", "a", tie, "d", 0.1, "sqrt(dmd)"))
    got = SurveyComposition(_sections((a, a))).survey().cov_nev
    # the same weights with no run variable: depth from surface, less 1500 m
    # below it
    by_hand = _model(("walk", "a", tie, "d", 0.1,
                      "sqrt(min(tmd,1500+0*tmd)*(1-min(max(tmd-1500,0*tmd),1+0*tmd))"
                      "+max(tmd-1500,0*tmd))"))
    want = _survey(by_hand, MD, INC, AZI).cov_nev
    np.testing.assert_allclose(got, want, rtol=1e-9, atol=1e-12)


def test_names_that_differ_by_capitals_are_one_source():
    rows = [("decg", "a", "g", "d", 0.36, "1"), ("mis", "i", "g", "d", 0.1, "sin(inc)")]
    low = _model(*rows)
    up = _model(*[(r[0].upper(), *r[1:]) for r in rows])
    same = SurveyComposition(_sections((low, dict(low, x=1)))).survey().cov_nev
    got = SurveyComposition(_sections((low, up))).survey().cov_nev
    np.testing.assert_allclose(got, same, rtol=1e-12)
    # and it is the single survey: one realisation through both runs
    single = _survey(low, MD, INC, AZI).cov_nev
    np.testing.assert_allclose(got[-1], single[-1], rtol=1e-9)


def test_wells_share_a_source_named_in_other_capitals():
    low = _survey(_model(("decg", "a", "g", "d", 0.36, "1")), MD, INC, AZI)
    up = _survey(_model(("DECG", "a", "g", "d", 0.36, "1")), MD, INC, AZI)
    codes, a, b = source_vectors(low, up, "global")
    assert codes == ("decg",)
    np.testing.assert_allclose(a, b)


def test_two_names_in_one_model_that_differ_by_capitals_stay_apart():
    assert source_keys(["DECG", "Dref", "DREF"]) == {
        "DECG": "decg", "Dref": "Dref", "DREF": "DREF"}


@pytest.mark.parametrize("azi", [0.0, 20.0, 90.0, 215.0, 300.0])
def test_a_lateral_error_in_vertical_hole_is_across_the_stated_azimuth(azi):
    """An angle of 0.01 rad, over 75 m of the 100 m (the station the survey
    starts from is exact, and owns half of the first leg), moves the end by
    0.75 m: at right angles to the azimuth for ``l``, along it for ``i``."""
    a = azi * RAD
    for vector, way in (("l", [-np.sin(a), np.cos(a), 0.0]),
                        ("i", [np.cos(a), np.sin(a), 0.0])):
        s = _survey(_model(("t", vector, "s", "-", 1.0, "0.01")),
                    [0.0, 50.0, 100.0], [0.0] * 3, [azi] * 3)
        np.testing.assert_allclose(
            s.cov_nev[-1], 0.75 ** 2 * np.outer(way, way), atol=1e-9, err_msg=vector)
