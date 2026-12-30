"""A survey built from another one keeps its azimuths, whichever north the
original is referenced to.

A Survey holds its angles on grid. Built again from those with the original
true-north or magnetic header, they are converted a second time: the azimuths,
and the covariance and separation factor that read them, move by the
convergence (and declination). Reference: the same well on a grid header.
"""
import numpy as np
import pytest

from welleng.clearance import IscwsaClearance, MahalanobisClearance
from welleng.combination import combine_surveys
from welleng.composition import SurveyComposition, SurveySection
from welleng.hierarchy import (
    Field, Organisation, Site, Well, Wellbore, WellNetwork,
)
from welleng.node import Node
from welleng.survey import (
    Survey, SurveyHeader, func, interpolate_md, interpolate_mds,
    interpolate_survey, interpolate_survey_tvd, project_to_target,
    slice_survey, splice_surveys,
)

CONV, DEC, KOP = 1.5, 5.0, 900.0
TO_REF = {"grid": 0.0, "true": CONV, "magnetic": CONV - DEC}
#: stations at the path's breaks (kick-off 600, KOP 900, tangent 1500), few between
MD = np.array([0.0, 300.0, 600.0, 700.0, 800.0, 900.0, 1000.0, 1200.0, 1500.0,
               2000.0, 3000.0])
MODELS = ("MWD+IFR1", "GYRO-MWD", "ISCWSA MWD Rev5.11")
REFS = ("true", "magnetic")
BUCKETS = ("cov_nev", "cov_nev_random", "cov_nev_systematic",
           "cov_nev_global", "cov_nev_well")


def _path(ref, turn=0.0, part=slice(None)):
    inc = np.interp(MD, [0.0, 600.0, 1500.0], [0.0, 0.0, 60.0])
    # a vertical station is stored with grid azimuth 0, so it is stated so here
    azi = np.where(inc == 0.0, 0.0, 150.0 + turn * np.clip(
        MD - KOP, 0.0, 600.0) / 600.0) + TO_REF[ref]
    return dict(md=MD[part], inc=inc[part], azi=azi[part], deg=True,
                header=SurveyHeader(
                    b_total=55_000.0, dip=74.0, declination=DEC,
                    convergence=CONV, azi_reference=ref, latitude=54.0,
                    vertical_section_azimuth=150.0 + TO_REF[ref],
                    longitude=-118.0, G=9.80665))


@pytest.mark.parametrize("model", MODELS)
@pytest.mark.parametrize("ref", REFS)
def test_one_section_composed_is_the_survey(ref, model):
    single = Survey(**_path(ref), error_model=model)
    composed = SurveyComposition([
        SurveySection(**_path(ref), error_model=model, tool_id="a")]).survey()
    np.testing.assert_allclose(composed.pos_nev, single.pos_nev, atol=1e-8)
    for name in BUCKETS:
        want = getattr(single, name)
        np.testing.assert_allclose(getattr(composed, name), want,
                                   atol=1e-9 * np.abs(single.cov_nev).max(),
                                   err_msg=name)


@pytest.mark.parametrize("ref", REFS)
def test_two_tools_composed_do_not_depend_on_the_reference(ref):
    def compose(r):
        return SurveyComposition([
            SurveySection(**_path(r, part=slice(0, 6)), error_model="MWD+IFR1",
                          tool_id="a"),
            SurveySection(**_path(r, part=slice(5, None)),
                          error_model="GYRO-MWD", tool_id="b")]).survey()
    a, b = compose(ref), compose("grid")
    np.testing.assert_allclose(a.pos_nev, b.pos_nev, atol=1e-8)
    np.testing.assert_allclose(a.cov_nev, b.cov_nev,
                               atol=1e-9 * np.abs(b.cov_nev).max())


@pytest.mark.parametrize("kop", [KOP, None])
@pytest.mark.parametrize("method", [IscwsaClearance, MahalanobisClearance])
@pytest.mark.parametrize("ref", REFS)
def test_separation_factor_does_not_depend_on_the_reference(ref, method, kop):
    def sf(r):
        ref_well = Survey(**_path(r, turn=0.0), error_model="GYRO-MWD")
        offset = Survey(**_path(r, turn=40.0), error_model="GYRO-MWD")
        if kop is None:        # two wells, 50 m apart at surface
            offset = Survey(**_path(r, turn=40.0), error_model="GYRO-MWD",
                            start_nev=[50.0, 0.0, 0.0])
            return np.ravel(method(ref_well, offset).sf)
        return np.ravel(method(ref_well, offset, kop_depth=kop).sf)
    np.testing.assert_allclose(sf(ref), sf("grid"), rtol=1e-6)


@pytest.mark.parametrize("ref", REFS)
def test_a_slice_and_a_tvd_interpolation_keep_the_azimuths(ref):
    s = Survey(**_path(ref, turn=40.0))
    np.testing.assert_allclose(slice_survey(s, 5, 9).azi_grid_rad,
                               s.azi_grid_rad[5:9], atol=1e-12)
    t = interpolate_survey_tvd(s, step=100.0)
    at = np.searchsorted(t.md, s.md)
    np.testing.assert_allclose(t.azi_grid_rad[at], s.azi_grid_rad, atol=1e-9)


@pytest.mark.parametrize("ref", REFS)
def test_two_surveys_fused_on_their_angles_keep_the_path(ref):
    def fuse(r):
        def well(model):
            path = _path(r, turn=40.0)
            path["header"].xcl_representation = "dia"
            return Survey(**path, error_model=model)
        return combine_surveys(well("MWD+IFR1"), well("GYRO-MWD"), MD,
                               space="dia", return_trajectory=True)
    a, b = fuse(ref), fuse("grid")
    np.testing.assert_allclose(a.pos_fused, b.pos_fused, atol=1e-6)
    # both surveys are of one path, so the fused path is that path
    path = Survey(**_path(ref, turn=40.0))
    np.testing.assert_allclose(a.pos_fused, path.pos_nev, atol=1e-6)


@pytest.mark.parametrize("ref", ("grid",) + REFS)
def test_a_projection_reaches_its_target(ref):
    s = Survey(**_path(ref, turn=40.0))
    target = s.pos_nev[-1] + 500.0 * s.vec_nev[-1] + np.array([60.0, 40.0, 0.0])
    path = project_to_target(s, Node(pos=target.tolist()), dls_design=3.0)
    np.testing.assert_allclose(path.pos_nev[-1], target, atol=1e-2)


@pytest.mark.parametrize("ref", REFS)
def test_control_point_error_does_not_depend_on_the_reference(ref):
    a, b = (func(1e-3, Survey(**_path(r, turn=40.0)), True, 0.0)
            for r in (ref, "grid"))
    np.testing.assert_allclose(a, b, atol=1e-6)


@pytest.mark.parametrize("ref", ("grid",) + REFS)
def test_a_derived_survey_keeps_its_header_and_vertical_section(ref):
    """The header's reference and vertical section azimuth are the caller's;
    the section is the path's offset along grid 150, whichever north is used."""
    s = Survey(**_path(ref, turn=40.0), error_model="MWD+IFR1")
    along = np.array([np.cos(np.radians(150.0)), np.sin(np.radians(150.0))])
    target = s.pos_nev[-1] + 500.0 * s.vec_nev[-1]
    clearance = IscwsaClearance(s, Survey(
        **_path(ref), error_model="MWD+IFR1", start_nev=[50.0, 0.0, 0.0]),
        kop_depth=KOP)
    projected = project_to_target(s, Node(pos=target.tolist()))
    for name, d in {
        "slice": slice_survey(s, 0, 9),
        "tvd": interpolate_survey_tvd(s, step=100.0),
        "projection": projected,
        "clearance offset": clearance.off,
    }.items():
        assert d.header.azi_reference == ref, name
        assert d.header.vertical_section_azimuth == pytest.approx(
            s.header.vertical_section_azimuth), name
        section = (d.pos_nev[:, :2] - np.asarray(d.start_nev)[:2]) @ along
        if name in ("slice", "tvd"):
            np.testing.assert_allclose(d.vertical_section, section, atol=1e-6,
                                       err_msg=name)
        d.set_vertical_section(150.0 + TO_REF[ref])
        moved = d.vertical_section
        d.header.azi_reference = "grid"
        d.set_vertical_section(150.0)
        np.testing.assert_allclose(moved, d.vertical_section, atol=1e-6,
                                   err_msg=name)
    assert projected.err is not None
    np.testing.assert_allclose(projected.cov_nev[0], s.cov_nev[-1], rtol=1e-6)


@pytest.mark.parametrize("kop", [KOP, None])
@pytest.mark.parametrize("ref", ("grid",) + REFS)
def test_a_survey_returned_on_grid_keeps_its_vertical_section(ref, kop):
    """These return a grid header: its vertical section azimuth is on grid too,
    so the section is still the path's offset along grid 150."""
    path = _path(ref, turn=40.0)
    given = path["header"].vertical_section_azimuth
    s = Survey(**path, error_model="MWD+IFR1")
    along = np.array([np.cos(np.radians(150.0)), np.sin(np.radians(150.0))])
    clearance = IscwsaClearance(s, Survey(
        **_path(ref), error_model="MWD+IFR1", start_nev=[50.0, 0.0, 0.0]),
        **({} if kop is None else {"kop_depth": kop}))
    for name, d in {
        "composition": SurveyComposition([SurveySection(
            **path, error_model="MWD+IFR1", tool_id="a")]).survey(),
        "interpolate_md": interpolate_md(s, 1700.0),
        "interpolate_mds": interpolate_mds(s, [650.0, 1700.0]),
        "interpolate_survey": interpolate_survey(s, step=100.0),
        "clearance ref": clearance.ref,
        "clearance reference": clearance.reference,
    }.items():
        assert d.header.vertical_section_azimuth == pytest.approx(
            np.radians(150.0 + TO_REF[d.header.azi_reference])), name
        section = (d.pos_nev - d.pos_nev[0])[:, :2] @ along
        np.testing.assert_allclose(d.vertical_section, section, atol=1e-6,
                                   err_msg=name)
    assert s.header.vertical_section_azimuth == given
    assert s.header.azi_reference == ref


@pytest.mark.parametrize("ref", ("grid",) + REFS)
def test_a_well_spliced_from_its_two_parts_is_the_well(ref):
    s = Survey(**_path(ref, turn=40.0), error_model="MWD+IFR1")
    spliced = splice_surveys([slice_survey(s, 0, 6), slice_survey(s, 5)])
    assert spliced.header.azi_reference == ref
    np.testing.assert_allclose(spliced.pos_nev, s.pos_nev, atol=1e-6)
    np.testing.assert_allclose(spliced.azi_grid_rad, s.azi_grid_rad, atol=1e-9)
    np.testing.assert_allclose(spliced.cov_nev, s.cov_nev, rtol=1e-9)


@pytest.mark.parametrize("model", ["BLIND", "UNKNOWN", "MWD+IFR1", "GYRO-MWD"])
@pytest.mark.parametrize("ref", REFS)
def test_the_covariance_does_not_depend_on_the_reference(ref, model):
    """BLIND and UNKNOWN build their vertical-station vectors themselves, on
    true north; they were read from the header's own north."""
    a, b = (Survey(**_path(r, turn=40.0), error_model=model).cov_nev
            for r in (ref, "grid"))
    np.testing.assert_allclose(a, b, atol=1e-9 * np.abs(b).max())


@pytest.mark.parametrize("ref", REFS)
def test_the_first_station_allowance_does_not_depend_on_the_reference(ref):
    def cov(r):
        path = _path(r, turn=40.0, part=slice(5, None))
        path["header"].first_station_allowance = "uncorrelated"
        s = Survey(**path, error_model="ISCWSA MWD Rev5.11")
        return s.err.errors.cov_NEV_tie, s.cov_nev
    (tie, a), (tie_grid, b) = cov(ref), cov("grid")
    assert np.trace(tie_grid) > 0.0
    np.testing.assert_allclose(tie, tie_grid, atol=1e-9 * np.trace(tie_grid))
    np.testing.assert_allclose(a, b, atol=1e-9 * np.abs(b).max())


@pytest.mark.parametrize("ref", ("grid",) + REFS)
def test_a_network_read_back_holds_the_same_well(ref):
    s = Survey(**_path(ref, turn=40.0))
    well = Well(id="w", name="w", parent=Site(
        id="s", name="s", parent=Field(
            id="f", name="f", parent=Organisation(id="o", name="o"))))
    network = WellNetwork()
    network.add(Wellbore(id="b", name="b", parent=well, survey=s))
    back = WellNetwork.from_dict(network.to_dict())._nodes["b"].survey
    np.testing.assert_allclose(back.pos_nev, s.pos_nev, atol=1e-9)
    for name in ("azi_reference", "convergence", "declination", "dip",
                 "vertical_section_azimuth", "vertical_inc_limit"):
        assert getattr(back.header, name) == getattr(s.header, name), name
