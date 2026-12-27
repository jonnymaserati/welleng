"""Kick tolerance: temperature gradient, section breaks, fracture data behind casing.

Reference: an independent gas column, ``dP/dz = g rho(P, T(z))`` integrated
with ``scipy.integrate.solve_ivp`` from the gas top at the shoe (pressure at
the fracture limit) down to the mud line, volume ``integral C rho / rho_bh dz``.
It shares only the Hall-Yarborough Z with the code under test. Uniform well:
shoe 6500 ft, TD 10500 ft, 12 ppg mud, BHP 6402 psi, fracture 14 ppg.
"""
import numpy as np
import pytest
from scipy.integrate import solve_ivp

from welleng.kick_tolerance import WellSection, analytical_kick_tolerance
from welleng.kick_tolerance.migration import G_PSI_PER_PPG_FT as G
from welleng.kick_tolerance.migration import _z_at

SH, TD, BHP, MUD, T_BH, CAP = 6500.0, 10500.0, 6402.0, 12.0, 660.0, 0.046
P_ATM = 14.7
M_OVER_R = 16.043 / 10.7316 / 7.48052          # methane, ppg per (psi/degR)
KW = dict(bhp_psi=BHP, rho_mud_ppg=MUD, gas_bh_state=(None, T_BH, None, None))
PP = (np.array([0.0, TD]), np.array([10.5, 11.0]))
FP = (np.array([0.0, TD]), np.array([14.0, 14.0]))
HOLE = [WellSection(0.0, SH, 0.066, False), WellSection(SH, TD, CAP, True)]
GEOTHERMAL = ([0.0, TD], [60.0 + 459.67, 200.0 + 459.67])


def _rho(p, t):
    p = p + P_ATM                              # gauge in, absolute in the gas law
    return p * M_OVER_R / (_z_at(p, t) * t)


def _own_column(temp):
    """Bottom-hole influx [bbl] with the gas top at the shoe at its limit."""
    line = lambda z: BHP - G * MUD * (TD - z)                     # noqa: E731
    f = lambda z, y: [G * _rho(y[0], temp(z)),                     # noqa: E731
                      CAP * _rho(y[0], temp(z)) / _rho(BHP, T_BH)]
    hit = lambda z, y: y[0] - line(z)                              # noqa: E731
    hit.terminal = True
    q = solve_ivp(f, (SH, TD), [14.0 * G * SH, 0.0], rtol=1e-11, atol=1e-9,
                  events=hit)
    return float(q.y_events[0][0][1])


@pytest.mark.parametrize("mode", ["exact", "conservative"])
def test_a_temperature_gradient_runs_at_the_bottom_hole_temperature(mode):
    """With one temperature per gas column, a gradient read high (more influx
    than the well holds). The case now runs at the bottom-hole temperature,
    which the reference puts below the gradient answer, and says so."""
    geo = analytical_kick_tolerance(HOLE, PP, FP, gas_density_mode=mode,
                                    geothermal=GEOTHERMAL, **KW)
    iso = analytical_kick_tolerance(HOLE, PP, FP, gas_density_mode=mode, **KW)
    assert geo.max_influx_bbl == iso.max_influx_bbl
    assert geo.temperature_note is not None and iso.temperature_note is None
    with_gradient = _own_column(lambda z: np.interp(z, *GEOTHERMAL))
    assert geo.max_influx_bbl < with_gradient                     # 58.2 against 64.5


def test_exact_mode_matches_the_reference_at_one_temperature():
    r = analytical_kick_tolerance(HOLE, PP, FP, gas_density_mode="exact", **KW)
    assert r.max_influx_bbl == pytest.approx(_own_column(lambda z: T_BH), rel=1e-4)


def test_a_section_break_of_equal_capacity_changes_nothing():
    """The per-section sum took Z at the MUD pressure of each piece's base, the
    gas pressure only at the bubble's base: breaks inside the bubble read up to
    0.8 % high. Splitting the open hole without changing its capacity must not
    move the answer beyond the 1 psi rounding of the Z lookup (1e-4)."""
    cuts = (SH, 7000.0, 7500.0, 8000.0, TD)
    split = [HOLE[0]] + [WellSection(a, b, CAP, True) for a, b in zip(cuts, cuts[1:])]
    whole = analytical_kick_tolerance(HOLE, PP, FP, gas_density_mode="exact", **KW)
    parts = analytical_kick_tolerance(split, PP, FP, gas_density_mode="exact", **KW)
    assert parts.max_influx_bbl == pytest.approx(whole.max_influx_bbl, rel=1e-4)


def test_fracture_data_behind_casing_does_not_limit_the_influx():
    """A fracture table that starts above the shoe: its points behind casing
    were pinned as gas tops and enforced, so a value at 2000 ft, behind
    casing, limited the influx to 0.37 bbl."""
    behind = (np.array([0.0, 2000.0, SH, TD]), np.array([10.6, 10.6, 14.0, 14.0]))
    cut = analytical_kick_tolerance(HOLE, PP, FP, gas_density_mode="exact", **KW)
    full = analytical_kick_tolerance(HOLE, PP, behind, gas_density_mode="exact", **KW)
    assert full.max_influx_bbl == pytest.approx(cut.max_influx_bbl, rel=1e-9)


def test_a_table_with_two_values_at_one_depth_is_refused():
    """Two profiles pooled into one table: interpolation picked one value at a
    repeated depth with no warning."""
    pooled = (np.array([0.0, SH, SH, TD]), np.array([14.0, 14.0, 13.0, 14.0]))
    with pytest.raises(ValueError, match="two different values"):
        analytical_kick_tolerance(HOLE, PP, pooled, gas_density_mode="exact", **KW)
