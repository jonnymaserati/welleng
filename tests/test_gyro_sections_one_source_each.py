"""A gyro error that is independent between initialisations is one source per
section of the survey.

The random error of an initialisation, and the random walk after it, start
afresh where the survey is initialised again (ISCWSA Error Model Definition
Rev 5.13, Sec 7.3, Eqs 44-46). The station covariance is then a sum over the
sections. ``cov_nev_at``, a sidetrack clearance and a composed survey read the
sources one by one, and have to give that same sum.
"""
import json
import warnings
from pathlib import Path

import numpy as np
import pytest

from welleng.clearance import IscwsaClearance
from welleng.error import ErrorModel
from welleng.survey import Survey, SurveyHeader

MODELS = Path(__file__).parent / "test_data" / "spe90408_example_models"
MD = np.array([30.0 * i for i in range(151)])


def _well(model, again=60.0, start=(0.0, 0.0, 0.0)):
    """Builds, drops to 1 degree and builds again."""
    inc = np.interp(MD, [0, 300, 900, 1500, 1800, 2400, 4500],
                    [0, 0, 40, 1, 1, 60, 60])
    azi = np.where(MD < 1650, 60.0, again)
    header = SurveyHeader(
        name="well", latitude=60, b_total=50000, dip=70, declination=0,
        convergence=0, G=9.81, azi_reference="grid")
    with warnings.catch_warnings():
        warnings.simplefilter("ignore")
        return Survey(md=MD, inc=inc, azi=azi, header=header,
                      start_xyz=list(start), error_model=model)


def _model(name):
    if name.startswith("example"):
        return json.loads((MODELS / f"{name}.json").read_text())
    return name


@pytest.mark.parametrize("again", [60.0, 240.0])
@pytest.mark.parametrize("name", ["GYRO-NS-CT", "GYRO-NS-CT_Fl", "example_3"])
def test_the_interior_covariance_is_the_station_covariance_at_a_station(
        name, again):
    survey = _well(_model(name), again)
    assert any(c.endswith(" [2]") for c in survey.err.errors.errors)
    cov = np.asarray(survey.cov_nev)
    for i, md in enumerate(MD):
        np.testing.assert_allclose(
            survey.err.cov_nev_at(md), cov[i], rtol=0,
            atol=1e-12 * np.abs(cov).max())


def test_every_source_is_one_error_over_the_survey():
    survey = _well("GYRO-NS-CT")
    for name, src in survey.err.errors.errors.items():
        if src.propagation != "random":
            np.testing.assert_allclose(
                src.cov_NEV, np.einsum("ni,nj->nij", src.sigma_e_NEV,
                                       src.sigma_e_NEV),
                rtol=0, atol=1e-12 * max(np.abs(src.cov_NEV).max(), 1e-30),
                err_msg=name)


def test_a_section_finished_above_the_kop_adds_nothing_below_it():
    """What a finished section adds to the position stays the same below, so a
    sidetrack that starts there does not see it."""
    survey = _well("GYRO-NS-CT")
    clearance = IscwsaClearance(
        survey, _well("GYRO-NS-CT", start=(0.0, 60.0, 0.0)), kop_depth=1800.0)
    ki = clearance.kop_index
    first = survey.err.errors.errors["GXY-GRW [1]"].sigma_e_NEV
    assert np.abs(first[ki]).max() > 0
    np.testing.assert_allclose(first[ki:], first[ki:ki + 1].repeat(
        len(MD) - ki, axis=0), atol=1e-12)
    below = clearance._get_ref_cov_below_kop()
    for i in (ki + 1, ki + 20, len(MD) - 1):
        np.testing.assert_allclose(
            clearance._kop_cov_nev_at(MD[i]), below[i - ki],
            atol=1e-12 * np.abs(below).max())


def test_an_error_with_one_section_keeps_its_name():
    header = SurveyHeader(name="well", latitude=60, b_total=50000, dip=70,
                          declination=0, convergence=0, G=9.81,
                          azi_reference="grid")
    inc = np.interp(MD, [0, 300, 900, 4500], [0, 0, 60, 60])
    survey = Survey(md=MD, inc=inc, azi=np.full_like(MD, 60.0), header=header,
                    error_model="GYRO-NS-CT")
    assert set(survey.err.errors.errors) == set(survey.err.errors.em["codes"])


def test_an_error_model_keeps_the_same_total():
    """The split leaves the station covariance as the sum over the terms."""
    survey = _well("GYRO-NS-CT")
    errors = ErrorModel(survey, error_model="GYRO-NS-CT").errors
    total = sum(e.cov_NEV for e in errors.errors.values()) + errors.cov_NEV_tie
    np.testing.assert_allclose(errors.cov_NEVs[1:], total[1:], rtol=0,
                               atol=1e-12 * np.abs(total).max())
