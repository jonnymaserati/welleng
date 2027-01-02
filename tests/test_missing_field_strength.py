"""A survey uncertainty that uses the magnetic field is refused where the
header does not have it; no value is assumed."""
import json
from pathlib import Path

import numpy as np
import pytest

from welleng.errors.conformance import _bindings_from_survey
from welleng.survey import Survey, SurveyHeader

MD = np.array([0.0, 500.0, 1000.0, 1500.0, 2000.0])
INC = np.array([0.0, 0.0, 20.0, 40.0, 40.0])
FIELD = dict(b_total=50000.0, dip=70.0, declination=0.0)


def _header(**field):
    return SurveyHeader(
        name="well", latitude=60, G=9.81, azi_reference="true", **field)


def _survey(model=None, header=None):
    return Survey(
        md=MD, inc=INC, azi=np.full_like(MD, 60.0),
        header=_header(**FIELD) if header is None else header,
        error_model=model)


def _gyro_with(formula, intermediates=None):
    """A user's model of a gyro, with one azimuth term of ``formula``."""
    path = (Path(__file__).parent / "test_data" / "spe90408_example_models"
            / "example_1.json")
    model = json.loads(path.read_text())
    model["metadata"]["tool_type"] = "gyro"
    term = dict(model["terms"][0])
    term.update(
        name="USER", value=100.0, units="nT", propagation="systematic",
        depth_formula="0", inclination_formula="0", azimuth_formula=formula)
    model["terms"] = [term]
    if intermediates:
        model["edm_intermediates"] = intermediates
    return model


@pytest.mark.parametrize("value", [0.0, -50000.0, float("nan"), float("inf")])
@pytest.mark.parametrize("model", ["ISCWSA MWD Rev5.11", "MWD+SRGM"])
def test_a_magnetic_model_refuses_a_value_that_is_no_field_strength(
        model, value):
    with pytest.raises(ValueError, match="b_total"):
        _survey(model, _header(**{**FIELD, "b_total": value}))


def test_a_magnetic_model_refuses_a_field_strength_taken_away():
    header = _header(**FIELD)
    header.b_total = None
    with pytest.raises(ValueError, match="b_total"):
        _survey("ISCWSA MWD Rev5.11", header)


@pytest.mark.parametrize("formula, field", [
    ("sin(Inc)*sin(AzT)/BField", "b_total"),
    ("sin(Inc)*sin(AzT)/Bfield", "b_total"),
    ("sin(Inc)*tan(Dip)", "dip"),
    ("sin(Inc)*sin(AzM)", "declination"),
])
def test_a_term_that_uses_the_field_is_refused_without_it(formula, field):
    """Also for a model that says it is a gyro's."""
    model = _gyro_with(formula)
    without = {k: v for k, v in FIELD.items() if k != field}
    with pytest.raises(ValueError, match=f"'USER'.*{field}"):
        _survey(model, _header(**without))
    assert np.isfinite(_survey(model).cov_nev).all()


def test_a_zero_field_strength_is_refused_by_the_term():
    with pytest.raises(ValueError, match="b_total"):
        _survey(_gyro_with("sin(Inc)/BField"),
                _header(**{**FIELD, "b_total": 0.0}))


def test_a_gyro_model_needs_no_field_strength():
    header = _header(**FIELD)
    header.b_total = None
    np.testing.assert_array_equal(
        _survey("GYRO-NS-CT", header).cov_nev, _survey("GYRO-NS-CT").cov_nev)


def test_the_conformance_bindings_refuse_too():
    survey = _survey()
    survey.header.b_total = 0.0
    with pytest.raises(ValueError, match="b_total"):
        _bindings_from_survey(survey)


def test_a_field_strength_used_through_an_intermediate_formula_is_refused():
    model = _gyro_with("second", [
        {"name": "first", "value": 1.0, "formula": "sin(inc)/mtot"},
        {"name": "second", "value": 1.0, "formula": "first*sin(azt)"}])
    assert np.isfinite(_survey(model).cov_nev).all()
    with pytest.raises(ValueError, match="'USER'.*b_total"):
        _survey(model, _header(dip=70.0, declination=0.0))
