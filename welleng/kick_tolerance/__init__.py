"""Tier-0 single-bubble kick-tolerance subpackage (clean-room).

Public single-bubble kick-tolerance closed form (Eqs. A-1...A-9 of the public
SPE paper SPE-208788-PA) with a clean-room Hall & Yarborough (1973) real-gas
Z-factor backend for the Tier-0 pure-methane influx.

Model class & scope (what this is, and is NOT)
----------------------------------------------
This is a **single-bubble, quasi-static, deterministic** kick-tolerance calculator.
One coherent (insoluble) gas influx is sized by the shoe / weak-zone pressure
balance (the closed form) and marched up the annulus with Boyle + real-gas Z +
optional temperature expansion (the migration engine). It is **CONSERVATIVE
(safe-side)**: a single coherent slug imposes the GREATEST shoe pressure, so the
tolerable influx it returns is a LOWER BOUND on what a real dispersed / multiphase
influx would allow. The literature confirms the direction -- dynamic multiphase
simulators return a HIGHER kick tolerance (SPE-208788-PA; Kiani Nassab et al.,
SPE-202426-PA, Fig. 12: static single-bubble 13-16 bbl vs dynamic ~17 bbl).

It is **NOT a transient two-phase flow simulator**: no gas/liquid slip or holdup,
no flow-regime transitions, no gas dissolution into the mud, no transient annulus
temperature (that is OLGA / Drillbench / "Simulator D" territory). Use this as a
fast, reproducible, conservative well-control **barrier check**. A full multiphase
model would only RELAX (raise) the tolerance -- a casing-design margin-recovery
tool, not a safety improvement -- and its transient two-phase hydraulics belong
with a hydraulics kernel, not here.

WORST-CASE PORE PRESSURE -- the stated convention (READ THIS)
--------------------------------------------------------------
**welleng uses PP + kick intensity, floored at the mud hydrostatic.**

    scenario_P_td = max( (PP + kick_intensity) * g * D_td ,  rho_mud * g * D_td )

This is a CHOICE, and it is the single biggest source of disagreement between
kick-tolerance numbers in the industry. Santos & Sonnemann, *Transitional Kick
Tolerance*, SPE-159175-MS (2012), names the two families in common use:

* **PP+KI** -- "Predicted pore pressure + kick intensity". What we implement.
* **MW+KI** -- "Current Mud Density + kick intensity", i.e. the worst case is
  referenced to the fluid in the hole rather than to the predicted pore
  pressure.

They give different answers, and the paper is blunt about the consequence: *"one
big issue in the industry today is the lack of consistency about KT calculation,
leading to significant confusion and increased risk"*, from *"methods which
provide widely diverging results"*. It also warns that "several, slightly
different ways" exist WITHIN each family -- our mud-hydrostatic floor is one such
variation, so quoting "PP+KI" alone does not pin the number either.

Quote the convention with the number. Two engineers can both be right and
disagree by a wide margin, and neither will know why unless it is stated.

Not implemented: **Transitional Kick Tolerance** (the same paper) -- KT as a
curve over the whole hole section rather than a single value at section TD. The
paper's criticism that the industry focuses "almost exclusively on the KT at the
end of a hole section" applies to this package as it stands.

STRING POSITION -- the stated convention (READ THIS)
----------------------------------------------------
**A kick tolerance is a number about a stated configuration, and this is ours.**
The engine can place the string anywhere; the convention below is what the
REPORTED quantity means, not what the code is capable of. Quote it with the
number.

* **Drilling case** (``drill_kick``, and the sectioned solvers used for it) --
  the **BHA is ON BOTTOM**. There is no string-position variable: the geometry is
  fixed and the kick margin is carried in the bottom-hole pressure. Nothing is
  searched over, because nothing moves.

* **Swab case** (``swab_kick``, tripping) -- the string position IS a variable,
  because the BHA can intercept the bubble at any depth as it is run in. The
  worst interception is **COMPUTED, not assumed.**

  Industry commonly assumes the worst case is *bubble top at the shoe with the
  bit at the bubble's bottom*. We do not assume it, because we can afford to
  solve for it -- and it is **NOT conservative**. The worst case has the bubble
  top at the BINDING depth, which is the shoe only when the shoe is what binds.
  Measured against the true worst: the shoe assumption is +0.68%, +0.79% and
  **+25.42%** high on a well whose weak zone sits below the shoe. It has the
  right shape and the wrong depth.

  The true worst is determinate, not a search: the gas length ``L(d)`` is
  density-driven and capacity-independent, so for each candidate binding depth
  ``d`` the worst string position is ``d + L(d)``.

MAASP -- the stated convention (READ THIS)
------------------------------------------
``maasp()`` reports **MAASP at the casing shoe**, the industry definition::

    MAASP = P_frac(shoe) - g.rho_mud.shoe

That is what a driller computes by hand and what belongs under a field labelled
"MAASP". It is deliberately NOT redefined. ``limiting_psi`` carries the
generalisation -- the same quantity minimised over every *exposed* depth. The two
are identical for a constant fracture gradient, because ``g.d.(FP_emw - rho_mud)``
grows with depth so the shallowest exposed point governs; they separate only when a
weak zone sits below the shoe, and then the conventional number is the higher, less
safe one (``governed_by_shoe`` tells you which case you are in).

Three properties that are easy to assume wrongly:

* **Shut in.** Annular pressure loss is NOT deducted -- APL is a *circulating*
  term, and subtracting it would understate the closed-in limit.
* **Mud-filled annulus.** MAASP is a PLANNING number, not the shut-in limit during
  a kick: with influx in the annulus the column is lighter than mud and the surface
  pressure that breaks the shoe down is a different quantity -- the one the
  kick-tolerance solve computes. **Do not compare a live SICP against MAASP and
  conclude the shoe is safe.**
* **``g`` does NOT cancel**, unlike the kick tolerance itself. MAASP is a difference
  of two large pressures rather than an equivalent-mud-weight ratio, so a source
  quoting ``g = 0.0521`` differs from welleng's ``0.0519481`` by 0.3%.
  Expect that when reconciling against hand calcs and textbook examples.

A fully cased hole RAISES: nothing is exposed, so MAASP is undefined and the
governing limit is casing burst instead.

Related shut-in quantities ``sidp_psi`` and ``sicp_psi`` are reported per
``MigrationStep``. **SICP is a SCHEDULE, not a single value** -- it rises as the
bubble expands and migrates, so any displayed SICP must say which position it is.

INFLUX DENSITY <-> GRADIENT (READ THIS if you compare against a standard)
-------------------------------------------------------------------------
``ppg_to_gradient(rho_ppg)`` and ``gradient_to_ppg(psi_per_ft)``, and the influx
gradient is reported on the result as ``rho_influx_gradient_psi_per_ft`` beside
``rho_influx``.

**Why it exists.** The well-control literature quotes influx **gradients**, not
densities -- NOGEPA-50 states a gas range of 0.05-0.15 psi/ft -- so this is how a
practitioner checks welleng's computed density against the standard they work to.

**Which constant, and why it matters.** In SI a gradient needs no constant at all: it
is ``rho * g`` [Pa/m]. The field form folds ``g`` into a ppg->psi/ft factor and there
are THREE in circulation, differing by ~0.3%::

    0.0519481  G_PSI_PER_PPG_FT  -- what THIS engine weights columns with; exact,
                                    from standard gravity
    0.05200    NOGEPA_G          -- the mandated NOGEPA-50 constant
    0.05210    SPE-208788-PA, and this engine up to welleng 0.31.3

These functions use the **ENGINE's** constant, deliberately, so a reported gradient
reproduces the column weight actually applied. Unlike a kick tolerance expressed in
equivalent mud weights, the constant does **NOT** divide out here -- it is an absolute
gradient, so the full 0.3% is present. Want another convention? Multiply explicitly, so
the choice is visible at the call site.

**Comparison only -- NOT an input path.** Converting a quoted gradient to a density and
feeding it to the engine is hand-injected gas properties arriving through the front
door. That is what the gas-property overrides ``Z_s`` / ``Z_td`` / ``rho_gas_s``
are for, and they exist for ONE purpose: reproducing a published worked example
against the paper's own tabulated gas properties, independently of our Z backend
(``tests/test_spe208788_worked_example.py`` does exactly this). **They are not a way
to describe a real influx** -- a non-methane influx goes in as a **composition** and
welleng computes the density itself. Use this to check agreement, not to override it.

UNITS -- the field-units contract (READ THIS)
---------------------------------------------
**Every input and output of this subpackage is in US oilfield field units**,
deliberately, to match the validation papers (SPE-208788, NOGEPA, API RP 59) and
industry KT practice. This diverges from welleng's SI convention: it is the ONE
field-units subpackage. Unit conversion is a BOUNDARY concern -- a caller (API, GUI,
notebook) converts to/from these units with Pint (``welleng.units`` = a pint
registry), the engine itself never converts. The canonical units are:

    quantity              unit        engine parameters (examples)
    --------------------  ----------  -----------------------------------------
    density / mud weight  ppg         rho_mud, rho_mud_ppg, rho_gas_s
    pressure (equiv. MW)  ppg         PP, kick_intensity, P_lot, pp/fp profiles
    pressure (gauge)      psi         P_apl, bhp_psi, P_bh and the pressures returned;
                                       the gas law adds 14.7 psi itself. A name in
                                       ``_psia`` is absolute
    depth / length        ft          D_td, D_lot, section top/bottom, profile depths
                                       -- ALL depths are TRUE VERTICAL DEPTH (TVD)
    temperature           degF        T_s, T_td  (KickInputs)
    temperature           degR        T_bh in gas_bh_state; temp-profile callables
    volume                bbl         influx, kick tolerance, kt_threshold
    annular capacity      bbl/ft      V_dpa, WellSection.annular_capacity_bbl_per_ft
    inclination           deg         inc_shoe
    Z factor / fractions  -           Z_s, Z_td, gas mole fractions (dimensionless)

``gas_bh_state`` tuple = ``(P_bh [psi], T_bh [degR], Z [-], rho_gas [ppg])`` (any
element may be ``None`` -> computed). PP / fracture / kick-intensity are
mud-weight-EQUIVALENT densities (ppg), NOT absolute pressures. Temperatures are
degF on ``KickInputs`` but degR inside ``gas_bh_state`` and the temp-profile
callables -- note the difference. Per-parameter units are also restated in each
function/dataclass docstring.

Layout
------
* ``core``        -- the margin logic (KickInputs/KickResult, drill/swab cases).
* ``gas_z``       -- clean-room Hall & Yarborough (1973) Z-factor backend.
* ``envelope``    -- deterministic worst-credible-case barrier envelope.
* ``monotonicity``-- per-case SymPy monotonicity analysis feeding the envelope.

``core`` and ``gas_z`` depend only on the standard library plus numpy/scipy, so
they import with no optional dependencies. ``envelope`` and ``monotonicity``
require SymPy (the optional ``kick`` extra); when SymPy is absent the envelope
API is exposed as a stub that raises a helpful ImportError on use, so that
``import welleng`` (and the core kick-tolerance API) still works without it.
"""

from .core import (
    DEFAULT_MODEL_REVISION,
    MODEL_REVISIONS,
    KickInputs,
    KickResult,
    drill_kick,
    swab_kick,
    influx_column,
    resolve_gas_properties,
)
from .gas_z import (
    hall_yarborough_z,
    gas_density_ppg,
    methane_properties,
    gas_z,
    standing_pseudo_criticals,
    sutton_pseudo_criticals,
)
# Optional CoolProp real-EOS mixture backend (CO2 / CCUS). The import itself is
# safe without CoolProp -- the dependency is only imported when fluid_z_density
# is actually called (raises a helpful ImportError then, pointing at welleng[kick]).
from .gas_z_coolprop import (
    fluid_z_density,
    fluid_presets,
    fluid_aliases,
    FLUID_PRESETS,
)
# Gas-migration engine: bubble migration up the section-wise annulus checked
# against the pore/fracture (PPFP) envelope at every exposed depth (conservative,
# safe-side). numpy-only -- no optional dependency. The step trajectory is the
# animation data.
from .kill_sheet import (
    KillSheetInputs,
    KillSheetResult,
    MudModel,
    PumpSchedule,
    column_pressure,
    kill_sheet,
    string_capacity,
)
from .migration import (
    WellSection,
    MigrationStep,
    MigrationResult,
    KickToleranceResult,
    migrate,
    _max_influx_circulated,
    pressure_at_depth,
    linear_temp_profile,
)
# Analytical (breakpoint) kick-tolerance solver: the migration-form KT evaluated
# only at the breakpoints of P(gas position) -- the exact worst position, no march.
from .analytical import (
    analytical_kick_tolerance, AnalyticalKickTolerance,
    max_influx_contained_at_surface, swab_worst_bit,
)
# Catalogue-backed geometry: true annular capacity (bore - string), casing IDs
# from the API-5CT catalogue. catalog is imported lazily inside the builders.
from .geometry import annular_capacity, cased_section, open_hole_section
# NOGEPA-50 static single-shoe formula (the mandated baseline the migration
# engine's static reduction reproduces).
from .nogepa import nogepa_drilling_kick_tolerance, NogepaResult
from .migration import (
    maasp, MaaspResult, ppg_to_gradient, gradient_to_ppg,
    gas_state_from_density, GasState,
)

try:  # envelope/monotonicity need SymPy (optional 'kick' extra)
    from .envelope import evaluate_envelope, EnvelopeResult
except ImportError as _envelope_import_error:  # pragma: no cover - optional dep
    _ENVELOPE_IMPORT_ERROR = _envelope_import_error

    def evaluate_envelope(*args, **kwargs):
        """Stub raised when the optional ``kick`` extra (SymPy) is missing."""
        raise ImportError(
            "evaluate_envelope requires the optional 'kick' extra "
            "(SymPy). Install it with: pip install welleng[kick]"
        ) from _ENVELOPE_IMPORT_ERROR

    EnvelopeResult = None

__all__ = [
    "MODEL_REVISIONS",
    "DEFAULT_MODEL_REVISION",
    "KickInputs",
    "KickResult",
    "drill_kick",
    "swab_kick",
    "influx_column",
    "resolve_gas_properties",
    "evaluate_envelope",
    "EnvelopeResult",
    "hall_yarborough_z",
    "gas_density_ppg",
    "methane_properties",
    "gas_z",
    "standing_pseudo_criticals",
    "sutton_pseudo_criticals",
    "fluid_z_density",
    "fluid_presets",
    "fluid_aliases",
    "FLUID_PRESETS",
    "WellSection",
    "MigrationStep",
    "MigrationResult",
    "KickToleranceResult",
    "migrate",
    "pressure_at_depth",
    "linear_temp_profile",
    "analytical_kick_tolerance",
    "AnalyticalKickTolerance",
    "max_influx_contained_at_surface",
    "swab_worst_bit",
    "annular_capacity",
    "cased_section",
    "open_hole_section",
    "nogepa_drilling_kick_tolerance",
    "maasp",
    "MaaspResult",
    "ppg_to_gradient",
    # kill sheet
    "KillSheetInputs", "KillSheetResult", "MudModel", "PumpSchedule",
    "column_pressure", "kill_sheet", "string_capacity",
    "gradient_to_ppg",
    "gas_state_from_density",
    "GasState",
    "NogepaResult",
]
