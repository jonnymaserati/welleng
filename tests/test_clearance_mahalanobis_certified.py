"""
MahalanobisClearance.min_sf on the ISCWSA standard clearance set (Rev 5.11 error
model; k = 3.5, sigma_pa = 0.5 m, Sm = 0.3 m; radii 0.4572 m reference, 0.3048 m
offset), shown to be the minimum by branch and bound.

The separation factor is attained, so the reported value cannot be too low. That
it is not too high is shown here without the search under test: ``clearance_bound``
proves that no pair of points has a factor below ``value - TOL``.
Scenario 10 is taken from surface (no kick-off depth); its minimum
is 0 on the shared trunk, as is that of 09, where the holes overlap.
"""
import json
import warnings

import pytest
from clearance_bound import nothing_below

from welleng.clearance import MahalanobisClearance
from welleng.survey import Survey, SurveyHeader

with open("tests/test_data/clearance_iscwsa_well_data.json") as f:
    DATA = json.load(f)

HEADER = dict(latitude=60.0, b_total=50000.0, dip=70.0, declination=0.0,
              convergence=0.0, G=9.80665, azi_reference="grid",
              xcl_representation="dia")
K, SIGMA_PA, SM, R_REF, R_OFF = 3.5, 0.5, 0.3, 0.4572, 0.3048
TOL = 1e-5

# scenario: minimum separation factor
MINIMUM = {
    "01": 1.431287, "02": 3.483591, "03": 0.596540, "04": 0.478364,
    "05": 1.550993, "06": 1.072400, "07": 2.049556, "08": 1.651356,
    "09": 0.0, "10": 0.0, "11": 0.077964,
}


def _survey(name):
    w = DATA["wells"][name]
    with warnings.catch_warnings():
        warnings.simplefilter("ignore")
        return Survey(
            md=w["MD"], inc=w["IncDeg"], azi=w["AziDeg"],
            n=w["N"], e=w["E"], tvd=w["TVD"],
            radius=R_REF if name == "Reference well" else R_OFF,
            header=SurveyHeader(name=name, **HEADER),
            error_model="ISCWSA MWD Rev5.11",
        )


@pytest.fixture(scope="module")
def reference():
    return _survey("Reference well")


@pytest.mark.parametrize("scenario", sorted(MINIMUM))
def test_min_sf_is_the_minimum(reference, scenario):
    offset = _survey(f"{scenario} - well")
    got = MahalanobisClearance(
        reference, offset, k=K, sigma_pa=SIGMA_PA, Sm=SM).min_sf
    assert got == pytest.approx(MINIMUM[scenario], abs=2e-6)
    if got > 0.0:
        assert nothing_below(reference, offset, got - TOL, R_REF + R_OFF)
        # and the proof does not pass what is not so
        assert not nothing_below(reference, offset, got + TOL, R_REF + R_OFF)
