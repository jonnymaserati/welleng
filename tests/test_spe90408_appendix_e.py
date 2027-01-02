"""The gyro error model against the published covariances of SPE 90408.

SPE 90408-MS (Torkildsen et al. 2004) Appendix E gives the position
covariances of six Example Models on the three ISCWSA standard wells. A
correct implementation agrees to within 1 % of every value, or 2 units where
the value is below 200. Every value of the three tables that is reproduced
here (492) is met within that band.

The Example Models (Appendix D, Tables D1 to D7):

  - #1 xy accelerometers, xy stationary gyro.
  - #2 xy accelerometers, external reference, z continuous gyro.
  - #3 xyz accelerometers, xy stationary gyro to 17 deg, xy continuous above.
  - #4 xy accelerometers canted 17 deg and switched above 90 deg; continuous
    from surface, z gyro to 17 deg and xy gyro above; initialised by the xy
    gyro at 3 deg; 2500 m minimum distance between initialisations.
  - #5 xyz accelerometers, xyz stationary initialisation at the first station,
    xyz continuous gyro.
  - #6 xyz accelerometers, xyz stationary gyro.

What the published values assume, beside the models themselves:

  - **Station interval.** 10 m in curved sections (Definition of the ISCWSA
    Error Model Rev 5.13, section 7.3.1, item 3). The well files have up to
    30 m there, so the stations between are added (``_ten_metre_curves``).
  - **Grid north.** The azimuths and covariances are on grid north (SPE
    90408-PA, p. 11), and the gyro weights need true north. See
    ``CONVERGENCE``.
  - **Where the continuous survey is initialised.** A survey keeps its
    initialisation while it is above the initialisation inclination OR closer
    to the last one than the minimum distance (Appendix C box 11, as corrected
    in SPE 90408-PA, p. 11). Model #4 on well #3 is therefore initialised at
    surface and again at 2520 m, the first station past 2500 m with the well
    below 3 deg, and not where the well builds through 3 deg again at 2856 m.
    Model #3 has a stationary range, so dropping below 17 deg puts it in
    stationary mode and the rebuild initialises it, whatever the distance.
  - **Random errors across initialisations.** The random error of an
    initialisation and the random walk are one error until the next
    initialisation, and independent of it after that.

Earlier versions of this file said that the published values of Model #4 on
well #3 contradict themselves. They do not: the 2500 m was left out.

The model files are in ``tests/test_data/spe90408_example_models``.
"""
from __future__ import annotations

import json
import warnings
from pathlib import Path

import numpy as np
import pytest

import welleng as we
from welleng.survey import Survey, SurveyHeader, interpolate_mds
from welleng.errors.tool_errors import _json_to_em_adapter

DATA = Path(__file__).parent / "test_data"
FT = 0.3048          # foot -> metre
FT2 = FT * FT        # ft^2 -> m^2

# Paper's acceptance: within +/-1%, or +/-2 units where |value| < 200.
REL_TOL = 0.01
ABS_TOL_SMALL = 2.0
SMALL = 200

# --- SPE 90408-MS Appendix E reference covariances [NN, NE, NV, EE, EV, VV] ---
# Well #1 (Table E1) in m / m^2.
REF = {
    ("well1", "model_1"): {
        1200: [19, 0, 0, 18, 0, 2],
        2100: [1439, -373, -2, 144, -6, 9],
        5100: [134488, -35992, -18, 9807, -49, 137],
    },
    ("well1", "model_3"): {
        1200: [19, 0, 0, 18, 0, 2],
        2100: [923, -235, -2, 106, -6, 9],
        5100: [45445, -12136, -13, 3408, -38, 120],
        5400: [54685, -14608, -14, 4085, -39, 136],
        8000: [181521, -48567, -16, 13296, -38, 289],
    },
    # Model #5: XYZ accel + XYZ stationary (init at first station) + XYZ
    # continuous gyro (Table 3 + 6). Model #6: XYZ accel + XYZ stationary
    # (Table 3, full range). Both Well #1.
    ("well1", "model_5"): {
        1200: [19, 0, 0, 18, 0, 2],
        2100: [891, -226, -2, 104, -6, 9],
        5100: [43571, -11635, -13, 3274, -38, 120],
        5400: [52430, -14005, -14, 3924, -39, 136],
        8000: [174424, -46668, -16, 12788, -38, 289],
    },
    ("well1", "model_6"): {
        1200: [19, 0, 0, 18, 0, 2],
        2100: [758, -191, -2, 94, -6, 9],
        5100: [37936, -10122, -13, 2867, -38, 120],
        5400: [44826, -11964, -14, 3376, -39, 136],
        8000: [128301, -34301, -16, 9472, -38, 289],
    },
    # Model #2: XY accel + external-reference init (5deg) + Z continuous gyro
    # (Table 8, /cos -> diverges as inc->90deg, so 5400/8000 are blank in the
    # paper). Model #4: XY accel cant17 + XY stationary init 3deg + two
    # continuous zones (Z 0-17deg /cos, XY 17-150deg /sin), the independent
    # z/xy sources summed (App. C box 12).
    ("well1", "model_2"): {
        1200: [19, 0, 0, 18, 0, 2],
        2100: [1446, -376, -2, 144, -6, 9],
        5100: [86999, -23272, -18, 6400, -49, 137],
    },
    ("well1", "model_4"): {
        1200: [19, 0, 0, 18, 0, 2],
        2100: [940, -240, -2, 108, -6, 9],
        5100: [46086, -12308, -15, 3456, -41, 124],
        5400: [55449, -14814, -15, 4143, -43, 143],
        8000: [183899, -49206, -22, 13470, -54, 396],
    },
    # Well #2 (Table E2) in ft / ft^2 (checkpoints in ft).
    ("well2", "model_1"): {
        2000: [53, 0, 0, 49, 0, 10],
        5000: [278, -71, -55, 2293, -2, 54],
        7102: [1523, -858, -106, 4348, -48, 130],
        9398: [3209, -2483, -70, 11754, -66, 222],
        12500: [22661, -26724, -25, 42336, -23, 481],
    },
    ("well2", "model_3"): {
        2000: [53, 0, 0, 49, 0, 10],
        5000: [277, -75, -55, 2419, -2, 54],
        7102: [1725, -2187, -105, 4543, -48, 129],
        9398: [1540, -301, -68, 1133, -65, 218],
        12500: [3688, -4789, -31, 9211, -29, 441],
    },
    ("well2", "model_2"): {
        2000: [53, 0, 0, 49, 0, 10],
        5000: [289, -381, -55, 11193, -2, 54],
        7102: [6320, -10841, -106, 20872, -48, 130],
        9398: [4687, -1816, -70, 1939, -66, 222],
        12500: [12928, -19779, -25, 33482, -23, 481],
    },
    ("well2", "model_4"): {
        2000: [53, 0, 0, 49, 0, 10],
        5000: [278, -85, -55, 2714, -2, 54],
        7102: [1875, -2473, -104, 5089, -48, 128],
        9398: [1644, -356, -68, 1161, -64, 218],
        12500: [3910, -5154, -29, 9810, -26, 450],
    },
    ("well2", "model_5"): {
        2000: [53, 0, 0, 49, 0, 10],
        5000: [277, -77, -55, 2482, -2, 54],
        7102: [1682, -2187, -105, 4623, -48, 129],
        9398: [1528, -380, -68, 1015, -65, 218],
        12500: [3119, -3672, -31, 7034, -29, 441],
    },
    ("well2", "model_6"): {
        2000: [53, 0, 0, 49, 0, 10],
        5000: [277, -71, -55, 2290, -2, 54],
        7102: [1264, -759, -105, 4308, -48, 129],
        9398: [2340, -1922, -68, 11416, -65, 218],
        12500: [11018, -14867, -31, 30376, -29, 441],
    },
    # Well #3 (Table E3) in m / m^2. (Model #1 blank past 3000 m -- pure
    # stationary diverges as inc -> 90 deg; those checkpoints omitted.)
    ("well3", "model_1"): {
        1110: [13, 0, -2, 134, 0, 2],
        2460: [51, 0, -18, 1981, 0, 20],
        3000: [118, 43, -22, 2027, 1, 30],
    },
    ("well3", "model_3"): {
        1110: [13, 0, -2, 142, 0, 2],
        2460: [50, 0, -17, 2179, 0, 20],
        3000: [92, 41, -21, 2226, 1, 30],
        3720: [1229, 318, -25, 2202, -1, 40],
        4030: [1447, -147, -27, 2129, -1, 43],
    },
    # Model #2 on Well #3: Z continuous /cos -> diverges at 90deg, so the paper
    # blanks 3720/4030 (as for Model #1). Only the sub-90deg checkpoints exist.
    ("well3", "model_2"): {
        1110: [13, 0, -2, 514, 0, 2],
        2460: [51, 0, -18, 8352, 0, 20],
        3000: [140, 714, -22, 8702, 1, 30],
    },
    ("well3", "model_4"): {
        1110: [13, 0, -2, 155, 0, 2],
        2460: [51, 0, -17, 2385, 0, 20],
        3000: [92, 167, -21, 2488, 1, 30],
        3720: [1196, 1444, -26, 2382, -1, 41],
        4030: [1408, 1094, -27, 1423, -1, 44],
    },
    ("well3", "model_5"): {
        1110: [13, 0, -2, 147, 0, 2],
        2460: [50, 0, -17, 2227, 0, 20],
        3000: [93, 184, -21, 2338, 1, 30],
        3720: [1305, 1589, -25, 2220, -1, 40],
        4030: [1540, 1200, -27, 1163, -1, 43],
    },
    ("well3", "model_6"): {
        1110: [13, 0, -2, 134, 0, 2],
        2460: [50, 0, -17, 1980, 0, 20],
        3000: [89, 37, -21, 2024, 1, 30],
        3720: [887, 139, -25, 2259, -1, 40],
        4030: [923, -22, -27, 2948, -1, 43],
    },
}

FIXTURE = {
    "model_1": "example_1.json", "model_2": "example_2.json",
    "model_3": "example_3.json", "model_4": "example_4.json",
    "model_5": "example_5.json", "model_6": "example_6.json",
}


def _build_well1(gamma_deg: float = 0.0) -> Survey:
    """ISCWSA Standard Test Well #1 from the raw MWD test JSON.

    inc/azi are stored in *degrees* (max 90 / 75); header angles in radians.
    (The conformance helper ``standard_test_survey()`` double-converts inc via
    ``np.degrees`` -> a 90-radian well; don't use it for an absolute check.)

    ``gamma_deg`` shifts the gyro azimuth reference by the meridian convergence
    (App. E grid convention: gyro weights use true azi = grid + gamma). Well #1
    is ~0 convergence so this is unused here.
    """
    d = json.loads((DATA / "error_mwdrev5_1_iscwsa_data.json").read_text())
    sv, h = d["survey"], d["header"]
    sh = SurveyHeader(
        name="iscwsa-1", latitude=h["latitude"], b_total=h["b_total"],
        dip=np.degrees(h["dip"]), declination=np.degrees(h["declination"]),
        convergence=np.degrees(h.get("convergence", 0.0)),
        G=h["G"], azi_reference=h["azi_reference"],
        earth_rate=h.get("earth_rate"),
    )
    with warnings.catch_warnings():
        warnings.simplefilter("ignore")
        return Survey(md=np.array(sv["md"]), inc=np.array(sv["inc"]),
                      azi=np.array(sv["azi"]) + gamma_deg, header=sh)


def _build_well_from_fixture(num: int, gamma_deg: float = 0.0) -> Survey:
    """ISCWSA Standard Test Well #2/#3 geometry + reference params from a
    committed fixture (``tests/test_data/iscwsa_well{num}.json``).

    The geometry was extracted from the (gitignored) ISCWSA diagnostics
    ``.dat`` so that CI runs the validation against committed data rather than
    skipping it. MD in metres, inc/azi in degrees, azimuth true-referenced;
    the .dat's MWD covariances are not used (we validate against SPE 90408
    App. E, not the MWD numbers).

    ``gamma_deg`` shifts the gyro azimuth reference by the meridian convergence
    (App. E grid convention: gyro weights evaluate at true azi = grid + gamma;
    the output covariance is then rotated -gamma into the grid frame by the
    caller). See ``CONVERGENCE``."""
    d = json.loads((DATA / f"iscwsa_well{num}.json").read_text())
    h, sv = d["header"], d["survey"]
    sh = SurveyHeader(
        name=f"iscwsa-{num}", latitude=h["latitude"], b_total=h["b_total"],
        dip=h["dip"], declination=h["declination"], convergence=0.0,
        G=h["G"], azi_reference="true")
    with warnings.catch_warnings():
        warnings.simplefilter("ignore")
        return Survey(md=np.array(sv["md"]), inc=np.array(sv["inc"]),
                      azi=np.array(sv["azi"]) + gamma_deg, header=sh)


# well -> (builder, depth_to_m, cov_to_ref_unit). Well #2 is reported in feet
# by App. E (geometry is metric; convert the ft checkpoints + ft^2 covariances).
WELLS = {
    "well1": (_build_well1, 1.0, 1.0),
    "well2": (lambda g=0.0: _build_well_from_fixture(2, g), FT, 1.0 / FT2),
    "well3": (lambda g=0.0: _build_well_from_fixture(3, g), 1.0, 1.0),
}

# --- Recovered per-well meridian convergence (deg) ---------------------------
# App. E reports gyro covariances in the UTM GRID frame, but gyro weighting
# functions are referenced to TRUE north; the difference is the meridian
# convergence gamma. ISCWSA publishes only the UTM zone + latitude (not the
# surface longitude), so the exact gamma is not recoverable from published
# data -- it is BACK-CALCULATED here. Its legitimacy is that a SINGLE constant
# closes ALL Well #2 cells (180/180 = 6 models x 5 depths x 6 elements) for
# gamma in [1.0, 1.5] deg, and sits inside zone-15N's physical +/-1.4 deg bound
# at lat 28N -- i.e. an over-determined recovery, not a per-cell fudge. Well #1
# (zone 31N) ~ 0; Well #3 (zone 55S) is NOT a frame-rotation residual (no gamma
# helps it -- see the Model #4 notes), so it is left at 0.
CONVERGENCE = {"well2": 1.25}


def _ten_metre_curves(survey: Survey) -> Survey:
    """The survey with stations added so that no curved leg is over 10 m."""
    md = np.asarray(survey.md)
    extra = []
    for k in np.flatnonzero(np.asarray(survey.dogleg) > 1e-9):
        n = int(np.ceil((md[k] - md[k - 1]) / 10.0 - 1e-6))
        extra += [md[k - 1] + (md[k] - md[k - 1]) * j / n for j in range(1, n)]
    return interpolate_mds(survey, np.array(extra))


def _rotate_cov(cov: np.ndarray, angle_deg: float) -> np.ndarray:
    """Rotate each (3,3) NEV covariance by angle_deg in the N-E plane."""
    a = np.radians(angle_deg)
    c, s = np.cos(a), np.sin(a)
    R = np.array([[c, -s, 0.0], [s, c, 0.0], [0.0, 0.0, 1.0]])
    return np.einsum("ij,njk,lk->nil", R, cov, R)


def _example_model_cov(survey: Survey, fixture: str) -> np.ndarray:
    """Run an Example-Model JSON fixture through the interpreter on the survey
    and return the summed NEV covariance (n, 3, 3). The example models are
    fixtures, not registered tools, so borrow a wired ToolError and swap in
    the adapted ``em``."""
    with warnings.catch_warnings():
        warnings.simplefilter("ignore")
        em = we.error.ErrorModel(survey, error_model="GYRO-NS-CT")
    te = em.errors
    adapted = _json_to_em_adapter(
        json.loads((DATA / "spe90408_example_models" / fixture).read_text()))
    te.em = adapted
    te.errors = {}
    with warnings.catch_warnings():
        warnings.simplefilter("ignore")
        for code, entry in adapted["codes"].items():
            te.errors[code] = te._call_interpreter(
                code, entry["_iscwsa_term"], entry["magnitude"],
                entry["propagation"])
    n = len(survey.md)
    cov = np.zeros((n, 3, 3))
    for v in te.errors.values():
        assert v is not None and getattr(v, "cov_NEV", None) is not None, (
            "an Example-Model term produced no covariance")
        cov += np.asarray(v.cov_NEV)
    assert np.all(np.isfinite(cov)), "non-finite covariance"
    return cov


def _interp_cov(md: np.ndarray, cov: np.ndarray, target: float) -> np.ndarray:
    return np.array([[np.interp(target, md, cov[:, a, b]) for b in range(3)]
                     for a in range(3)])


@pytest.mark.parametrize("well,model,depth", [
    pytest.param(well, model, depth, id=f"{well}-{model}-{depth}")
    for (well, model), ref in REF.items() for depth in ref
])
def test_appendix_e(well, model, depth):
    builder, depth_to_m, cov_to_ref = WELLS[well]
    gamma = CONVERGENCE.get(well, 0.0)
    survey = _ten_metre_curves(builder(gamma))
    cov = _example_model_cov(survey, FIXTURE[model])
    if gamma:
        # the gyro weights ran on true north; turn the result to grid north
        cov = _rotate_cov(cov, -gamma)
    c = _interp_cov(np.asarray(survey.md), cov, depth * depth_to_m) * cov_to_ref
    got = (c[0, 0], c[0, 1], c[0, 2], c[1, 1], c[1, 2], c[2, 2])
    outside = [
        f"{name}: got {g:.2f}, published {r}"
        for name, g, r in zip(
            ("NN", "NE", "NV", "EE", "EV", "VV"), got, REF[(well, model)][depth])
        if abs(g - r) > (ABS_TOL_SMALL if abs(r) < SMALL else REL_TOL * abs(r))
    ]
    assert not outside, "\n".join(outside)


def _tool(survey: Survey, model: str, **parameters):
    """An Example Model on a survey, its ``parameters`` block changed: a value
    of ``None`` takes the parameter out."""
    source = json.loads(
        (DATA / "spe90408_example_models" / FIXTURE[model]).read_text())
    source["parameters"].update(parameters)
    source["parameters"] = {
        k: v for k, v in source["parameters"].items() if v is not None}
    with warnings.catch_warnings():
        warnings.simplefilter("ignore")
        tool = we.error.ErrorModel(survey, error_model="GYRO-NS-CT").errors
    tool.em = _json_to_em_adapter(source)
    return tool


def _bindings(survey: Survey) -> dict:
    return {"MD": np.asarray(survey.md), "Inc": np.asarray(survey.inc_rad),
            "AzT": np.asarray(survey.azi_true_rad)}


def test_model_4_is_initialised_at_surface_and_past_the_minimum_distance():
    survey = WELLS["well3"][0]()
    md = np.asarray(survey.md)
    first, second = _tool(survey, "model_4")._initialisations(_bindings(survey))
    assert (md[first.start], md[second.start]) == (0.0, 2520.0)
    assert first.stop == second.start and second.stop == len(md)
    assert np.degrees([first.inc, second.inc]) == pytest.approx([3.0, 3.0])


def test_a_survey_above_its_initialisation_inclination_is_not_initialised_again():
    """Well #1 stays above 3 deg for 6.5 km, well past the 2500 m."""
    survey = WELLS["well1"][0]()
    assert len(_tool(survey, "model_4")._initialisations(_bindings(survey))) == 1


def test_stationary_range_ends_the_initialisation():
    """With a stationary range to 2 deg, the rebuild on well #3 initialises the
    survey where it passes 3 deg or, as here, at the first station above 2."""
    survey = WELLS["well3"][0]()
    md, inc = np.asarray(survey.md), np.degrees(survey.inc_rad)
    found = _tool(
        survey, "model_4", xy_static_gyro_end_inc=np.radians(2.0),
        min_dist_between_initialisations=1e6)._initialisations(_bindings(survey))
    assert [md[i.start] for i in found] == [
        md[k] for k in range(1, len(md)) if inc[k] > 2.0 >= inc[k - 1]]
    assert all(np.degrees(i.inc) == pytest.approx(3.0) for i in found)
    # 2850 m is vertical and 2880 m is at 283 deg azimuth: on the leg between
    assert np.degrees(found[-1].azi) % 360 == pytest.approx(283.0)


@pytest.mark.parametrize("left_out", [
    "xy_static_gyro_end_inc", "min_dist_between_initialisations"])
def test_an_initialisation_inclination_needs_the_other_two_inputs(left_out):
    survey = WELLS["well3"][0]()
    with pytest.raises(ValueError, match=left_out):
        _tool(survey, "model_4", **{left_out: None})._initialisations(
            _bindings(survey))


def test_an_initialisation_in_the_stationary_range_is_refused():
    survey = WELLS["well3"][0]()
    with pytest.raises(ValueError, match="not modelled"):
        _tool(survey, "model_4", xy_static_gyro_end_inc=np.radians(
            17.0))._initialisations(_bindings(survey))
