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
from welleng.composition import SurveyComposition, SurveySection
from welleng.survey import (
    Survey, SurveyHeader, interpolate_survey_tvd, slice_survey,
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
    azi = 150.0 + turn * np.clip(MD - KOP, 0.0, 600.0) / 600.0 + TO_REF[ref]
    inc = np.interp(MD, [0.0, 600.0, 1500.0], [0.0, 0.0, 60.0])
    return dict(md=MD[part], inc=inc[part], azi=azi[part], deg=True,
                header=SurveyHeader(
                    b_total=55_000.0, dip=74.0, declination=DEC,
                    convergence=CONV, azi_reference=ref, latitude=54.0,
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
