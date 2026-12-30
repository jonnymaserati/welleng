"""Every propagation mode of a tool model reaches every result built from it.

The ISCWSA Definition (Rev 5) has four propagation modes: Random, Systematic,
Well by Well and Global. The Well by Well terms (declination and dip-dependent
declination of the MWD codes, among others) had two names, by how the model was
loaded, and two results each left out one of them: a composed survey lost them
for a code loaded by name, and a sidetrack clearance for a code passed as a
dictionary.

References: a composition of one section is the survey of that section, and the
covariance below a KOP is the sum over all the model's sources, whichever way
the model is loaded.
"""
import json
from pathlib import Path

import numpy as np
import pytest

import welleng
from welleng.clearance import IscwsaClearance, MahalanobisClearance, _kop_rule
from welleng.composition import SurveyComposition, SurveySection
from welleng.error import ERROR_MODELS
from welleng.errors.propagation import PROPAGATION_MODES, propagation_mode
from welleng.survey import Survey, SurveyHeader

JSON_DIR = Path(welleng.__file__).parent / "errors" / "iscwsa_json"
JSON_FILES = {p.stem: p for p in sorted(JSON_DIR.rglob("*.json"))}
BUCKETS = ("cov_nev_random", "cov_nev_systematic", "cov_nev_global",
           "cov_nev_well")
#: codes with Well by Well terms, two of them with the axial correction's
WELL_CODES = ("MWD+IFR1", "MWD+SRGM", "MWD+SRGM+AX+SAG", "MWD+IFR1+SAG+MS")
#: refused at construction (tests/test_all_registered_models_construct.py)
NOT_EVALUABLE = {"CB_Film_GMS", "CB_Film_GMS_Fl", "CB_Film_GSS",
                 "CB_Film_GSS_Fl"}
KOP = 900.0

#: stations at the path's breaks (kick-off 600, KOP 900, tangent 1500), few between
MD = np.array([0.0, 300.0, 600.0, 700.0, 800.0, 900.0, 1000.0, 1200.0, 1500.0,
               2000.0, 3000.0])


def _path(model, turn=0.0):
    # an inclination-only code is limited to a near-vertical hole
    top = 4.0 if "INC" in str(model).upper() else 80.0
    inc = np.interp(MD, [0.0, 600.0, 1500.0], [0.0, 0.0, top])
    azi = 330.0 + turn * np.clip(MD - KOP, 0.0, 600.0) / 600.0
    return dict(md=MD, inc=inc, azi=azi, deg=True, header=SurveyHeader(
        b_total=55_000.0, dip=74.0, declination=15.0, convergence=0.0,
        azi_reference="grid", latitude=54.0, longitude=-118.0, G=9.80665))


def _model(code, how):
    return code if how == "name" else json.loads(JSON_FILES[code].read_text())


def _assert_one_section_is_the_survey(model, label):
    single = Survey(**_path(label), error_model=model)
    composed = SurveyComposition([
        SurveySection(**_path(label), error_model=model, tool_id="a"),
    ]).survey()
    np.testing.assert_allclose(composed.cov_nev, single.cov_nev,
                               rtol=1e-9, atol=1e-12)
    total = sum(np.asarray(getattr(single, b)) for b in BUCKETS)
    np.testing.assert_allclose(total, single.cov_nev, rtol=1e-9, atol=1e-12)


@pytest.mark.parametrize("name", sorted(set(ERROR_MODELS) - NOT_EVALUABLE))
def test_one_section_composed_is_the_survey_by_name(name):
    _assert_one_section_is_the_survey(name, name)


@pytest.mark.parametrize("stem", sorted(set(JSON_FILES) - NOT_EVALUABLE))
def test_one_section_composed_is_the_survey_as_a_dictionary(stem):
    _assert_one_section_is_the_survey(_model(stem, "dict"), stem)


@pytest.mark.parametrize("how", ["name", "dict"])
@pytest.mark.parametrize("code", WELL_CODES)
def test_a_kop_keeps_every_source(code, how):
    """Below the KOP: the sum over all sources, written out here per mode."""
    ref = Survey(**_path(code), error_model=_model(code, how))
    off = Survey(**_path(code, turn=20.0), error_model=_model(code, how))
    c = IscwsaClearance(ref, off, kop_depth=KOP, minimize_sf=False)
    ki = int(np.flatnonzero(MD == KOP)[0])
    want = np.zeros((len(MD) - ki, 3, 3))
    modes = set()
    for e in ref.err.errors.errors.values():
        modes.add(e.propagation)
        depth_only = (np.abs(e.e_DIA[:, 1:]).max() < 1e-10
                      and np.abs(e.e_DIA[:, 0]).max() > 1e-10)
        if e.propagation == "random":
            part = e.cov_NEV[ki:] - (0.0 if depth_only else e.cov_NEV[ki])
        else:
            v = e.sigma_e_NEV[ki:] - (0.0 if depth_only else e.sigma_e_NEV[ki])
            part = np.einsum("ni,nj->nij", v, v)
        want[1:] += part[1:]
    assert "well" in modes
    np.testing.assert_allclose(c._get_ref_cov_below_kop(), want,
                               rtol=1e-9, atol=1e-12)
    np.testing.assert_allclose(c._kop_cov_nev_at(float(MD[-1])), want[-1],
                               rtol=1e-9, atol=1e-12)


@pytest.mark.parametrize("clearance", [IscwsaClearance, MahalanobisClearance])
@pytest.mark.parametrize("code", WELL_CODES)
def test_sidetrack_clearance_is_one_answer_by_name_and_as_a_dictionary(
        code, clearance):
    """The two routes evaluate the weights in separate code, hence 1e-6."""
    sf = [np.asarray(clearance(
        Survey(**_path(code), error_model=_model(code, how)),
        Survey(**_path(code, turn=20.0), error_model=_model(code, how)),
        kop_depth=KOP).sf, dtype=float) for how in ("name", "dict")]
    assert np.isfinite(sf[0]).any()
    np.testing.assert_allclose(sf[1], sf[0], rtol=1e-6)


def test_the_four_modes_by_name_and_by_letter():
    for letter, name in zip("RSWG", ("Random", "Systematic", "Well", "Global")):
        assert propagation_mode(letter) == propagation_mode(name) == name.lower()
        assert name.lower() in PROPAGATION_MODES
    assert propagation_mode("within_pad") == "well"


@pytest.mark.parametrize("bad", ["NotAMode", "", None, "B"])
def test_an_unknown_mode_is_refused_naming_the_term(bad):
    model = _model("MWD+IFR1", "dict")
    model["terms"][0]["propagation_mode"] = bad
    with pytest.raises(ValueError, match=model["terms"][0]["name"]):
        Survey(**_path("MWD+IFR1"), error_model=model)


def test_a_kop_refuses_a_source_of_unknown_mode():
    s = Survey(**_path("MWD+IFR1"), error_model="MWD+IFR1")
    source = next(iter(s.err.errors.errors.values()))
    source.propagation = "NotAMode"
    with pytest.raises(ValueError, match="NotAMode"):
        _kop_rule(source)
