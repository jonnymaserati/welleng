"""SPE-202426-PA (Kiani Nassab et al., 2022) Fig. 12 -- temperature sign validation.

Case 1 (underbalanced kick) geothermal-vs-isothermal influx-temperature effect on
kick tolerance. welleng is a static "Company Model"-type calculator, so it maps to
the two STATIC Company-Model points of Fig. 12 (it cannot reproduce the dynamic
Simulator-D point, a transient multiphase annulus-temperature simulation). Inputs
transcribed from the paper's Fig. 2 Case-1 table (PDF p.4), with the mud
hydrostatic at the 11.70 ppg equivalent static density the paper uses for Case 1
(p. 19: "0.50 ppg kick intensity over a 12.00 ppg mud ... An 11.70 ppg
equivalent static density (ESD) was considered for mud hydrostatic calculation").

Fig. 12 static dots, as read off the figure: geothermal ~15.8 bbl, isothermal
(150 degC everywhere) ~13.1 bbl. The paper's simulator gas has a specific gravity
of 0.7 (p. 19); these tests use methane.

The SIGN (geothermal > isothermal) is not interpretation: the closed form gives
A ∝ T_td / T_s, so a geothermal profile (T_td > T_s) inflates A -- and hence KT --
above any single-temperature isothermal (ratio = 1). Isothermal-at-TD is the
hottest shoe case and the most conservative. (NB: SPE-208788-PA's prose summary of
this figure states the opposite sign; the primary
figure + this closed form + welleng all give geothermal > isothermal.)
"""
import pytest

from welleng.kick_tolerance import KickInputs, drill_kick
from welleng.kick_tolerance.core import DEFAULT_MODEL_REVISION

M_TO_FT = 3.280839895
_c2f = lambda c: c * 9.0 / 5.0 + 32.0

# SPE-202426 Fig. 2, Case 1.
HOLE_IN, DP_IN = 6.125, 4.0
CASE1 = dict(
    rho_mud=11.70, PP=12.5, kick_intensity=0.0,    # ESD 11.70; PP = 12.00 mud + 0.50 KI
    P_lot=16.0, P_apl=160.0,
    D_lot=1500.0 * M_TO_FT, D_td=3200.0 * M_TO_FT,
    V_dpa=(HOLE_IN ** 2 - DP_IN ** 2) / 1029.4,
    # Fig. 12 is a published-result reproduction, so it runs the published
    # model. test_fig12_sign_survives_the_column_mean_revision checks that the
    # SIGN -- the physics claim, as opposed to the magnitudes -- is unchanged
    # under the shipped default.
    model_revision="spe-208788",
)
T_SHOE_GEO, T_TD_GEO = _c2f(100.0), _c2f(150.0)    # geothermal 100/150 degC
T_ISO = _c2f(150.0)                                 # isothermal = TD temp everywhere


def _kt(t_s, t_td):
    return drill_kick(KickInputs(T_s=t_s, T_td=t_td, **CASE1)).capacity


def test_fig12_geothermal_greater_than_isothermal():
    """Sign: geothermal KT > isothermal KT (isothermal-at-TD is the conservative,
    hottest-shoe case). Backed by A ∝ T_td/T_s."""
    geo = _kt(T_SHOE_GEO, T_TD_GEO)
    iso = _kt(T_ISO, T_ISO)
    assert geo > iso
    # welleng's self-consistent magnitudes (locks the reproduction).
    assert geo == pytest.approx(13.70, abs=0.01)
    assert iso == pytest.approx(11.66, abs=0.01)
    # ~15% apart, as Fig. 12's ~15.8 and ~13.1 dots.
    assert (geo - iso) / geo == pytest.approx(0.148, abs=0.02)


def test_fig12_sign_survives_every_revision():
    """The SIGN is physics, not a convention, so it must hold under EVERY
    revision -- including the default, where the influx is evaluated at the
    bubble's own state (mud beneath it) rather than after a whole-open-hole gas
    gradient. Magnitudes move; geothermal > isothermal does not."""
    kw = {k: v for k, v in CASE1.items() if k != "model_revision"}

    def kt(t_s, t_td):
        return drill_kick(KickInputs(T_s=t_s, T_td=t_td, **kw)).capacity

    from welleng.kick_tolerance.core import MODEL_REVISIONS
    for revision in sorted(MODEL_REVISIONS):
        g = drill_kick(KickInputs(T_s=T_SHOE_GEO, T_td=T_TD_GEO,
                                  model_revision=revision, **kw)).capacity
        i = drill_kick(KickInputs(T_s=T_ISO, T_td=T_ISO,
                                  model_revision=revision, **kw)).capacity
        assert g > i, f"{revision}: geothermal {g:.4f} !> isothermal {i:.4f}"


def test_fig12_against_static_company_model_dots():
    """Fig. 12's two static Company-Model dots, read off the figure (geothermal
    ~15.8, isothermal ~13.1). The default model lands within 1 bbl of both; the
    published (spe-208788) model reads 2.1 and 1.4 bbl below them, the safe side.
    The dynamic Simulator-D point (17 bbl) is a transient simulation welleng
    does not attempt to reproduce."""
    kw = {k: v for k, v in CASE1.items() if k != "model_revision"}
    geo_default = drill_kick(KickInputs(T_s=T_SHOE_GEO, T_td=T_TD_GEO, **kw)).capacity
    iso_default = drill_kick(KickInputs(T_s=T_ISO, T_td=T_ISO, **kw)).capacity
    assert geo_default == pytest.approx(15.8, abs=1.0)
    assert iso_default == pytest.approx(13.1, abs=1.0)
    assert _kt(T_SHOE_GEO, T_TD_GEO) < 15.8 and _kt(T_ISO, T_ISO) < 13.1


def test_fig12_A_scales_as_Ttd_over_Ts():
    """The mechanism behind the sign: A ∝ T_td / T_s (absolute degR). Isolated by
    INJECTING fixed gas properties, so only the temperatures move (with auto
    Hall-Yarborough props T_s also drags Z_s / rho_gas_s, adding a few % on top --
    which is why the KT gap is ~14.8% vs the pure-T 13.4%; the sign is unaffected)."""
    from welleng.kick_tolerance.core import constant_A, fahrenheit_to_rankine
    fixed = dict(Z_s=1.10, Z_td=1.10, rho_gas_s=1.5, **CASE1)  # gas props held fixed
    a_geo = constant_A(KickInputs(T_s=T_SHOE_GEO, T_td=T_TD_GEO, **fixed))
    a_iso = constant_A(KickInputs(T_s=T_ISO, T_td=T_ISO, **fixed))
    # T_td is 150 degC in both; only T_s differs -> A ratio == T_s_iso / T_s_geo.
    ratio = fahrenheit_to_rankine(T_ISO) / fahrenheit_to_rankine(T_SHOE_GEO)
    assert a_geo / a_iso == pytest.approx(ratio, rel=1e-9)
    assert a_geo > a_iso


def test_the_default_matches_what_the_paper_actually_STATES():
    """Assert against the paper's words, not against dots read off its figure.

    A previous version of this test compared the default to "~16 and ~13 bbl"
    and concluded it read +9% ANTI-CONSERVATIVE. Those are not published values
    -- they are our reading of Fig. 12. The paper states a RELATIONSHIP:

        "The geothermal assumption is conservative in this case, with a 7%
         resulting change in KT when compared with Simulator D. The isothermal
         assumption is more conservative, giving 23% lower KT."

    So geo = 0.93 x SimD and iso = 0.77 x SimD, hence iso/geo = 0.8280. That is
    the quantity to check, and it is dimensionless -- immune to the figure
    reading, and to any absolute offset between our model and his.

    On it the DEFAULT agrees to 2.2% and is CLOSER than the frozen revision
    (2.8%).
    """
    kw = {k: v for k, v in CASE1.items() if k != "model_revision"}

    def ratio(revision):
        def kt(t_s, t_td):
            return drill_kick(KickInputs(
                T_s=t_s, T_td=t_td, model_revision=revision, **kw)).capacity
        return kt(T_ISO, T_ISO) / kt(T_SHOE_GEO, T_TD_GEO)

    stated = (1.0 - 0.23) / (1.0 - 0.07)          # 0.8280

    default = ratio(DEFAULT_MODEL_REVISION)
    frozen = ratio("spe-208788")

    assert default == pytest.approx(stated, rel=0.03)
    assert abs(default - stated) < abs(frozen - stated), (
        "the corrected influx basis should track the paper's stated relationship "
        "at least as well as the published-model revision"
    )
