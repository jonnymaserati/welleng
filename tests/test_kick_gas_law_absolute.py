"""Kick tolerance: the gas law takes absolute pressure.

Bottom-hole, fracture and mud pressures are gauge (a full mud column reads zero
at surface). Z, gas density and the volume ratio need gauge plus one atmosphere;
taken at gauge the influx read up to 0.13 % low where fracture limits it.

Reference values: an independent gas column, ``dP/dz = g rho(P + 14.7, T)``
integrated with ``scipy.integrate.solve_ivp`` from the gas top at its fracture
limit down to the mud line, sharing only the Hall-Yarborough Z. Shoe 6500 ft,
TD 10500 ft, 12 ppg mud, BHP 6402 psi, methane at 660 degR throughout.
"""
import numpy as np
import pytest

from welleng.kick_tolerance import (
    WellSection, _max_influx_circulated, analytical_kick_tolerance, migrate,
    pressure_at_depth,
)
from welleng.kick_tolerance.analytical import _top_for_bottom
from welleng.kick_tolerance.migration import (
    G_PSI_PER_PPG_FT as G, _as_temp_callable, _resolve_bh_state,
)

SH, TD = 6500.0, 10500.0
KW = dict(bhp_psi=6402.0, rho_mud_ppg=12.0, gas_bh_state=(None, 660.0, None, None))
PP = (np.array([0.0, TD]), np.array([10.5, 11.0]))
FP = (np.array([0.0, TD]), np.array([14.0, 14.0]))
WEAK = (np.array([0.0, 7999.0, 8000.0, 8001.0, TD]),
        np.array([14.0, 14.0, 13.0, 14.0, 14.0]))


def _hole(*open_sections):
    return [WellSection(0.0, SH, 0.066, False)] + [
        WellSection(a, b, c, True) for a, b, c in open_sections]


UNIFORM = _hole((SH, TD, 0.046))


@pytest.mark.parametrize("sections,fp,reference,gauge", [
    (UNIFORM, FP, 56.836, 56.769),
    (UNIFORM, WEAK, 42.936, 42.906),
    (_hole((SH, 7500.0, 0.046), (7500.0, TD, 0.060)), FP, 62.570, 62.493),
])
def test_exact_mode_matches_the_column_at_absolute_pressure(
        sections, fp, reference, gauge):
    """``gauge`` is the same column with gauge pressure in the gas law."""
    r = analytical_kick_tolerance(sections, PP, fp, gas_density_mode="exact", **KW)
    assert r.max_influx_bbl == pytest.approx(reference, abs=0.005)
    assert abs(r.max_influx_bbl - gauge) > 0.02


@pytest.mark.parametrize("mode", ["conservative", "exact"])
def test_the_bubble_and_the_pressure_profile_agree(mode):
    """The bubble top for a pinned bottom (one code path) and the pressure at
    that top (another) hold the same gas: mass from the profile equals the
    influx. A gauge/absolute mismatch between them would break it."""
    gas_bh = _resolve_bh_state(KW["gas_bh_state"], KW["bhp_psi"])
    b, influx = 9000.0, 20.0
    sections = [WellSection(0.0, TD, 0.046, True)]
    common = dict(bhp_psi=KW["bhp_psi"], rho_mud_ppg=KW["rho_mud_ppg"],
                  gas_bh=gas_bh, gas_density_mode=mode)
    top = _top_for_bottom(b, influx, sections, TD,
                          temp_fn=_as_temp_callable(None, 660.0), **common)
    p_top, p_bot = pressure_at_depth(
        np.array([top, b]), gas_top_tvd=top, gas_bottom_tvd=b, bottom_tvd=TD,
        n_sub=400, **common)
    weight = (p_bot - p_top) * 0.046 / G       # ppg.bbl in the column
    assert weight == pytest.approx(influx * gas_bh[3], rel=1e-3)


def test_ideal_gas_volume_ratio_is_in_absolute_pressure():
    """Boyle at surface: V_top (P_top + 14.7) = V_bh (P_bh + 14.7)."""
    r = migrate([WellSection(0.0, TD, 0.046, True)], PP, FP, influx_bbl_bh=0.05,
                ideal_gas=True, n_steps=20, **dict(KW, bhp_psi=G * 12.0 * TD,
                                                 gas_bh_state=(None, 660.0, 1.0, None)))
    s = r.steps[-1]
    assert s.gas_top_tvd == 0.0
    volume = 0.046 * s.gas_length_ft
    assert volume * (s.sicp_psi + 14.7) == pytest.approx(
        0.05 * (G * 12.0 * TD + 14.7), rel=1e-3)


def test_march_and_breakpoint_solver_agree():
    march = _max_influx_circulated(UNIFORM, PP, FP, n_steps=300, **KW).max_influx_bbl
    solver = analytical_kick_tolerance(UNIFORM, PP, FP, **KW).max_influx_bbl
    assert solver == pytest.approx(march, rel=0.01)
