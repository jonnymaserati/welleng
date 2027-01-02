# welleng

[![Open Source Love svg2](https://badges.frapsoft.com/os/v2/open-source.svg?v=103)](https://github.com/jonnymaserati/welleng/blob/main/LICENSE)
[![Status](https://img.shields.io/badge/status-beta-yellow.svg)](https://pypi.org/project/welleng/)
[![PyPI version](https://img.shields.io/pypi/v/welleng)](https://pypi.org/project/welleng/)
[![Python](https://img.shields.io/pypi/pyversions/welleng)](https://pypi.org/project/welleng/)
[![Downloads](https://static.pepy.tech/personalized-badge/welleng?period=total&units=international_system&left_color=grey&right_color=orange&left_text=Downloads&kill_cache=1)](https://pepy.tech/project/welleng)
[![License](https://img.shields.io/badge/License-Apache%202.0-blue.svg)](https://opensource.org/licenses/Apache-2.0)
[![welleng-tests Actions Status](https://github.com/jonnymaserati/welleng/workflows/welleng-tests/badge.svg)](https://github.com/jonnymaserati/welleng/actions)
[![DOI](https://img.shields.io/badge/DOI-10.5281%2Fzenodo.20968887-blue)](https://doi.org/10.5281/zenodo.20968887)

> **This repository is in maintenance mode.** Defects are still fixed here. New
> functionality is offered through version 2 of the [welleng API](https://api.welleng.org),
> where the code has been rewritten to be easier to maintain, faster and more scalable.

[welleng] is a collection of tools for Wells/Drilling Engineers, with a focus on well trajectory design and analysis.

## Features

- **Survey listings** — generate and interpolate well trajectories using minimum curvature or maximum curvature methods
- **Well bore uncertainty** — ISCWSA MWD Rev 5.11 error model (validated 35/35 sources against all three ISCWSA example workbooks), legacy Rev4 for back-compat, and OWSG **gyro** tool stacks (north-seeking stationary, mixed continuous, gyro-MWD) driven by the new ISCWSA JSON schema and an Excel-formula interpreter
- **Clearance & Separation Factors** — the standard ISCWSA separation rule (within 0.5% of ISCWSA test data), the **exact combined-ellipsoid Mahalanobis method** (`MahalanobisClearance` — same collision/clear verdicts as the rule but up to ~1.44× less conservative, analytic and mesh-free), and a mesh-based method using the [Flexible Collision Library]
- **Well path creation** — the `connector` module builds trajectories between start/end locations automatically, backed by an analytic, vectorized closed-form curve-hold-curve (CLC) point-to-target solver (`sawaryn_analytical` — every solution + the minimum-measured-depth path) with radius-sweep and R1×R2 drillable-region tooling
- **Vertical section, TVD interpolation, project-ahead** — common survey planning tools
- **Torque and drag** — simple torque/drag model with architecture module
- **Kick tolerance** — deterministic single-bubble kick-tolerance engine (drill and swab cases): the mandated NOGEPA-50 static formula, a whole-path gas-migration check over the pore–fracture envelope, and an exact analytical breakpoint solver, reproducing the published worked examples of SPE-208788-PA, SPE-202426-PA (Kiani Nassab) and Santos (SPE/IADC-140113); real-gas *Z* via a clean-room Hall–Yarborough backend with an optional CoolProp EOS backend for CO₂/CCUS mixtures; deviated-well aware; reports the shut-in quantities SIDP, SICP and MAASP, the last both at the shoe (the industry convention) and minimised over every exposed depth, which differ when a weak zone sits below the shoe
- **Visualization** — interactive 3D via [vedo]/VTK or browser-based via plotly (requires `easy` install)
- **Data exchange** — import/export Landmark .wbp files; read EDM datasets; a streaming **WITSML 1.4.1.1** (`1series`) reader (`welleng.exchange.witsml.open_witsml`) that indexes a directory or multi-GB zip of logs by decompressing only header prefixes, exposes channel discovery (`find`) and lazy per-log `curves()`, and reads tubular/BHA component tallies — validated against the public Equinor Volve realtime export
- **Geomagnetic reference lookup** — fetches WMM/IGRF field values from the BGS web service when not supplied (given a real well location)

### Selecting an error model

`Survey`/`SurveyHeader` take an `error_model` name — **switch models by changing the
string**. The **default and recommended model is `"ISCWSA MWD Rev5.11"`**: the current
ISCWSA standard, validated 35/35 sources against all three ISCWSA example workbooks.
Omit `error_model` (leave it `None`) for no uncertainty calculation.

```python
import welleng as we

we.error.get_error_models()            # -> list every available model name

# magnetic models need a real geomagnetic reference: set b_total/dip/
# declination on the header, or give latitude/longitude (+ survey_date)
# for an automatic lookup — package defaults are refused
header = we.survey.SurveyHeader(
    name="my well", b_total=50_800., dip=72., declination=-1.5,
)
survey = we.survey.Survey(
    md, inc, azi, header=header,
    error_model="ISCWSA MWD Rev5.11",  # the standard; change this string to switch
)
cov = survey.err.errors.cov_NEVs       # NEV covariance per station
```

**Model families** (all selectable by name via `error_model=`):
- **Canonical ISCWSA MWD** — `"ISCWSA MWD Rev5.11"` (**default**, validated),
  `"ISCWSA MWD Rev4"` (legacy, to reproduce older results). (The older
  `"ISCWSA MWD Rev5"` name has been retired — use `"ISCWSA MWD Rev5.11"`.)
- **OWSG tool stacks** (Set A, JSON-driven) — the toolcode library:
  `"MWD+SRGM"`, `"MWD+SRGM+SAG"`, `"MWD+SRGM+AX"` (axial-interference correction),
  `"MWD+IFR1"` / `"MWD+IFR1+AX"` (in-field referencing), and the gyro stacks
  `"GYRO-NS"` (north-seeking stationary), `"GYRO-NS-CT"` (mixed continuous),
  `"GYRO-MWD"`. A `_Fl` suffix is the floating-rig variant.

> **Revisions.** welleng ships **Rev5-1 / Rev5.11** as the default. The older **OWSG
> Rev2** (2015) toolcodes can be regenerated from their workbooks with
> `python -m welleng.errors.tools.owsg_to_json`, but are not yet shipped as a
> selectable revision. Validate any model only
> against a **matching-revision** reference.

> **Error model update (welleng 0.10.0).** The MWD Rev 5 model has been brought
> into compliance with the ISCWSA Rev 5.11 example workbooks; select it as
> `"ISCWSA MWD Rev5.11"` (the older `"ISCWSA MWD Rev5"` name has since been
> retired). Its covariance differs slightly from welleng ≤ 0.9.x (the Rev 5.11
> corrections). `"ISCWSA MWD Rev4"` is unchanged for users who need to reproduce
> older results. See `welleng/errors/iscwsa_validate.py` for the validation harness
> used to audit against each ISCWSA example workbook.

> **Gyro support + JSON-driven tool models (welleng 0.11.0).** ISCWSA is
> moving its error-model standard from the legacy Excel workbooks to a
> machine-readable JSON schema at
> [`iscwsa/error-models`](https://github.com/iscwsa/error-models). welleng
> 0.11 ships ahead of that transition: a vendored copy of the schema
> (pinned to upstream SHA `c7af784` at
> `welleng/errors/iscwsa_schema/`), a ~95-line Excel-formula interpreter
> at `welleng/errors/interpreter.py`, and the full OWSG Set A library
> (~100 tool models, including the gyro stacks) generated as ISCWSA
> JSON at `welleng/errors/iscwsa_json/owsg_a/`. Use them via
> `Survey(error_model='GYRO-NS' | 'GYRO-NS-CT' | 'GYRO-MWD' | 'MWD+SRGM' | ...)`.
> See `examples/gyro_survey_example.py` for a side-by-side MWD/gyro
> position-uncertainty comparison.
>
> The legacy hand-coded MWD path is **untouched** — the canonical
> strings (`'ISCWSA MWD Rev4'`, `'ISCWSA MWD Rev5'`, `'ISCWSA MWD Rev5.11'`)
> still route through the production engine, so existing users see no
> behaviour change unless they opt in to a JSON-driven tool name.

> **Parallel-paths conformance harness.** Every term that exists in *both*
> the legacy hand-coded dispatcher and the new JSON+interpreter path is
> diff-tested at machine precision in CI (`tests/test_iscwsa_json_conformance.py`).
> The harness also catalogues schema gaps it surfaces — terms that don't
> evaluate against the current draft schema (cross-station references like
> `MDPrev` / `AzPrev` / `IncPrev`, per-tool calibration constants like
> `NoiseReductionFactor`). Run `python -m welleng.errors.conformance --summary`
> for the agreement matrix. Findings are filed upstream as schema-feedback
> on the ISCWSA Discussions board.

> **Absolute validation against SPE 90408.** The conformance harness above
> compares the two welleng paths (and so cancels any shared scale error); on
> top of that, the gyro weight functions are now checked against the
> *published* position covariances in SPE 90408-MS (Torkildsen et al. 2004)
> Appendix E. All six Example Models, on all three ISCWSA wells, reproduce
> every value compared (492) within the paper's acceptance of 1%, or 2 units
> where the value is below 200. See `tests/test_spe90408_appendix_e.py`,
> which also states what the published values assume. The propagation engine is
> independently exact — MWD `cov_NEVs` matches the ISCWSA reference to 5e-5.

> **Analytic curve-hold-curve solver (welleng 0.14.0).** The `Connector`'s CLC
> point-to-target case is now solved in closed form (Sawaryn 2021, SPE-204111-PA)
> rather than iteratively: `solve_clc` returns every path to the target and the
> shortest one (about 1 to 5 ms a pair), and `max_radius` the largest radius that
> still reaches it.
> **Breaking:** infeasible targets now raise rather than silently tightening below
> the design DLS; opt-in `on_infeasible='max_radius'` returns the gentlest feasible
> curve. Companion paper:
> [doi:10.5281/zenodo.21130978](https://doi.org/10.5281/zenodo.21130978).

### New in 0.31

> **If you use `Connector` or `solve_clc`, update to 0.31.4.** Where two directions are to be
> joined over a leg that is short against the turn radius, earlier versions could miss the
> short path and return one with a full loop, or raise an error. On made-up legs of 30 to 100 m
> that turn at 1 degree per 30 m, 0.31.3 did so on 246 of 600.

> **If you use `IscwsaClearance` or `MahalanobisClearance`, update to 0.31.3.** Earlier
> versions could miss a place where two wells cross between survey stations, and report a
> separation factor that is too high, so a pair could read clear where it is not. It needs the
> wells to be near each other elsewhere too, such as a parallel run before the crossing, and is
> more likely with stations far apart. On one pair `MahalanobisClearance` gave 2.12 where the
> factor is 0.28.
>
> `MahalanobisClearance` also read too high where the holes are large beside the uncertainty,
> as it took the radii off along the line between the centres: by up to 2.7 % on the ISCWSA
> standard wells with 36 in and 24 in holes. On one pair made to show it, with the same holes,
> it gave 1.155 where the factor is 0.998.
>
> For a sidetrack against its parent `min_sf` is 0, as they share a hole at the kick-off. Read
> `min_sf_apart` for how close they pass after that.

> **If you use `SurveyComposition`, or a clearance with `kop_depth`, update to 0.31.3.**
> Earlier versions left out an error model's Well by Well terms (declination, for one), so
> the position uncertainty was too small: in a composed survey for a model loaded by name (up
> to 8 % on the models compared), and below the KOP for a model passed as a dictionary or read
> from an IPM file (separation factor up to 5 % too high). They also converted azimuths on
> true or magnetic north to grid twice, which moves both results, up or down, unless the
> convergence (and the declination, for magnetic) is zero; `project_to_target` missed its
> target for the same reason.

> **If you use the kick-tolerance engine, update to 0.31.3.** In earlier versions
> `analytical_kick_tolerance` read too high (more influx than the well tolerates) in three
> cases: with `check_depths` and a long tight section, such as drill collars, at the bottom
> of the hole (up to 13 % on the wells compared; fixed in 0.31.3); with a temperature that
> changes over the open hole (on one example 66.2 bbl, where a column integrated with its own
> temperature gives 64.5); and, in the `"exact"` mode, with a section break inside the gas
> bubble (up to 0.84 %). `KickInputs.from_survey` could also read too high where the
> inclination changes over the open hole; it now refuses such a survey.

- **NEV covariances are in grid north (breaking)**, the axes of the survey positions. Results
  change only where the grid convergence is not zero.
- **Default wellbore radius is 12 in in the survey's unit (breaking)**: 0.3048 in a metre
  survey, as before, and 1.0 in a feet survey.
- **Clearance searches every leg that can hold the closest point.** An approach between
  stations, or along a long sparse leg, could be missed and the separation factor read too
  high (completed in 0.31.3, see above). The offset covariance between stations now comes from the error model.
- **EDM survey headers are read per well and wellbore**, so a sidetrack's copies of its
  parent's surveys no longer pool on one header.
- **`solve_clc` flags a result that may miss a path** (`possibly_incomplete`), beside an arc
  of half a turn.

The [release notes](https://github.com/jonnymaserati/welleng/releases) list every change.

### New in 0.30

- **`Survey` has one anchor and one position array (breaking).** `start_xyz` and `start_nev`
  are the same point in two frames: give either; given both, they must agree or `Survey`
  raises — they are no longer added. `pos_nev`, `n`/`e`/`tvd`, `x`/`y`/`z` and `pos_xyz` are
  views of one array and cannot disagree. Supplied `n`/`e`/`tvd` are the station positions,
  kept as given; `supplied_residual` reports how far they sit from the minimum-curvature path.
  A `Survey` keeps a copy of its header rather than writing into the one passed in.
- **Clearance minima carry their real covariance.** `IscwsaClearance(minimize_sf=True)`
  inserted its between-station minima with zero covariance, overstating the separation factor
  there (by up to ~0.4 on the ISCWSA set). The minima are now inserted through
  `Survey.interpolate_mds` with the arc-faithful covariance, the value reported is the minimum
  the search found, and an offset station shared by two legs is one point. Station separation
  factors still reproduce the published ISCWSA set. On that set clearance is ~6× faster for
  station SFs and ~2.8× with `minimize_sf`.
- **`ErrorModel.cov_nev_at` refuses outside the survey.** It raises for a measured depth above
  the first station or beyond the last, rather than extrapolating a covariance for a depth that
  was never surveyed. Interior values are unchanged.
- **Schematics after plug and abandonment** — mechanical plugs (bridge plug, cement retainer),
  lengths of a string milled out, a string cut and pulled, and annular cement beyond the primary
  job (squeezes, perforate-wash-cement), drawn in the column, section and plumbing views.
- **Nest view of a multi-bore well** — `welleng.schematic.nest.render_nest` draws a parent bore
  and its sidetracks in swim lanes on a depth axis in TVD, MD, or MD with the clock paused at
  each branch point, so a connector no longer lands on the parent's completion. A lateral can
  leave through a milled window (`Wellbore.window_md`), a packer's OD may be left unrecorded,
  and `DepthResolver` gives attitude at an MD and every MD at a TVD.
- **`python -m welleng.lint`** checks a package for linear interpolation of a trajectory axis
  and for hand-written arc tangents (SLERP or Rodrigues form) — both of which the
  minimum-curvature methods on `MinCurve` / `Survey` already provide.

### New in 0.29

- **EDM reader, expanded** — the streaming Landmark **EDM / COMPASS** reader
  (`welleng.exchange.edm_stream.open_edm`) now surfaces the design tables, each opt-in and
  self-documenting via `reader.schema`: **assemblies** with Landmark's stored axial/burst/collapse
  ratings (`with_assemblies`), the **design load-case set** — load profiles + factors, per-depth
  custom loads, named loads, external-pressure params, dogleg overrides (`with_load_cases`), **fluid
  rheology** with Fann data, a **geometry scenario selector**, and geothermal in both point and
  gradient-attribute forms (`with_geopressure`).
- **Unified real-gas Z-factor** — `welleng.kick_tolerance.gas_z` switches Hall-Yarborough (gas
  gravity) ↔ CoolProp EOS (composition), with Sutton/Standing pseudo-criticals.
- **Thermal unit helpers** — `welleng.units` gains temperature (offset) vs temperature-delta,
  specific heat, thermal conductivity/diffusivity, heat-transfer coefficient, and gradient helpers.
- **Light minimum-curvature interpolation** — `welleng.utils.MinCurve` gains `interpolate(md)`
  (exact arc MD→position, no `Survey`), `interpolate_tvd(tvd)` (the reversal-robust inverse — every
  crossing) and `tvd_turning_points()`; `Survey` now delegates its TVD interpolation to them.

### New in 0.28

- **WITSML reader** — a streaming **WITSML 1.4.1.1** (`1series`) reader,
  `welleng.exchange.witsml.open_witsml`, for the industry XML drilling-data format. Point it at
  a directory or a multi-GB `.zip` of realtime logs (it indexes by decompressing only header
  prefixes, so it never has to read the data blocks to build its catalogue), then discover
  channels with `find(mnemonic)`, pull them lazily with `curves()` (nulls → `NaN`, time or depth
  index), and read tubular/BHA component tallies. Validated against the public Equinor **Volve**
  realtime export (18,814 logs). Few good open-source WITSML parsers exist — this is one.
- **EDM geopressure & geometry reader** — the streaming Landmark **EDM / COMPASS** export reader
  (`welleng.exchange.edm_stream.open_edm`) grows, opt-in via `with_geopressure=True`, to surface
  the large non-survey tables: `pore_pressure` / `frac_gradient` / `temperature` prognoses
  (phase-filtered, **pressure canonical**), as-run hole/casing `geometry`, `formations`,
  the per-rig dated `datum_set`, and the grade/material catalogue — each with a human-readable
  `schema` glossary so you never decode a raw `CD_*` code.
- **Directional Difficulty Index (DDI)** — `Survey.directional_difficulty_index()`, the
  Oag & Williams (IADC/SPE 59196) trajectory-complexity metric.
- **Kick tolerance without a thermal model** — a drilling kick tolerance can be computed from a
  supplied influx density alone; temperature is now optional.

### New in 0.26

- **Interior covariance, arc-faithful** — `ErrorModel.cov_nev_at(md)` evaluates the ISCWSA
  covariance directly ON the minimum-curvature arc at any measured depth, instead of
  interpolating the assembled matrix between stations (which under-reports the separation
  factor by up to ~25% near doglegs) or inserting a fake station (which adds a spurious
  measurement). Exact at both station ends; read the docstring for the geometry-dependent
  interior accuracy before relying on a low-inclination value.
- **`Connector(direct_only=True)`** — arcs may turn more than 180°, so a curve-hold-curve
  exists at almost any dogleg severity and "does a CLC exist here?" is *not* a reachability
  test. `direct_only=True` rejects long-way solutions, restoring a meaningful predicate.
- **Kick tolerance: `model_revision`** — ⚠️ **the default tolerable influx changes.** The A-5
  closed form evaluated the influx gas at the *shoe* temperature, but the gas column hangs
  below the shoe, so the shoe is its cool end; the denser gas inflated the constant and
  OVERSTATED the tolerable influx (~3% on the published example, ~8% on a steep gradient) —
  anti-conservative. Fixed, and the model is now versioned: pin
  `model_revision="spe-208788"` to reproduce any number computed with an earlier release.
  The default is now `"standard-gravity"`, which weighs fluid columns at 0.051948 psi/ft per
  ppg instead of the rounded 0.0521; pin `model_revision="bubble-state"` for the `drill_kick`
  and `swab_kick` numbers of 0.31.3. The analytical solver and the kill sheet use the new
  weight and take no revision. The revision travels on the result alongside the influx temperature and column height it
  resolved, so a stored calculation records what produced it.
- **`SurveyComposition`** — tie a well's survey sections into one continuous survey with
  per-component-correct covariance carry across tool changes.
- **COMPASS/EDM error-model import** — read an IPM straight out of an EDM export
  (`welleng.errors.edm_ipm`) and use it as a live error model, optionally normalised to
  self-contained term formulas.
- **`dp_basis` / `xcl_representation`** — switchable conventions for the position
  differential and for the XCLA/XCLH course-length terms.
- **Tubular catalogues** — API 5CT casing and tubing dimensions/grades via
  `welleng.catalog.Catalog`.

## Using welleng in production

welleng is free and open-source (**Apache-2.0**) and stays that way — the engine
implements *public* methods (ISCWSA / SPE / API), openly and inspectably validated
(conformance suite + CI).

The open version is provided **AS IS, without warranty** — ideal for research,
evaluation, and building on.

For **production well engineering** — a maintained, version-pinned, validated build
whose results are stood behind contractually, with support/SLA — a **commercial
offering is available**. The model is paid maintenance and support for welleng as a
production dependency: kept patched, conformance-current, and supported under a
commercial agreement (specific warranty and support terms are negotiated per
engagement). Get in touch: [jonnycorcutt@gmail.com](mailto:jonnycorcutt@gmail.com).

The maths is open; what's commercial is the **assurance, maintenance, and support**
around it.

## Support welleng
welleng is fuelled by copious amounts of coffee, so if you wish to supercharge development please donate generously:

<a href="https://www.buymeacoffee.com/jonnymaserati" target="_blank"><img src="https://cdn.buymeacoffee.com/buttons/v2/arial-yellow.png" alt="Buy Me A Coffee" width="217px" ></a>

## welleng API

New functionality is offered through version 2 of the [welleng API](https://api.welleng.org):
well engineering calculations over HTTP or MCP, with no local install. It covers well paths
and separation, pore and fracture pressure, kick tolerance, torque and drag, hydraulics and
cementing, casing loads, and plug and abandonment. It needs a key: there is a free trial, and
some calculations need a paid plan. The service is in beta, so check results before you rely
on them; see its [changelog](https://api.welleng.org/v2/changelog).

## Documentation

[Documentation] is available; the examples directory is often the best reference.

## Tech

[welleng] uses a number of open source projects:

* [trimesh] — loading and using triangular meshes
* [Flexible Collision Library] — fast collision detection
* [numpy] — scientific computing
* [scipy] — mathematics, science, and engineering
* [vedo] — 3D visualization based on VTK

## Installation

The default install includes core dependencies (numpy, scipy, pandas, etc.) and covers survey generation, error models, and trajectory design. Geomagnetic reference lookup (BGS web service) is built in. The `easy` extras add 3D visualization (vedo/VTK), network analysis, and mesh import. The `all` extras add mesh-based collision detection, which requires compiled dependencies.

You'll receive an `ImportError` with a suggested install tag if a required optional dependency is missing.

### Default install (core functionality, no visualization)
```
pip install welleng
```

### Easy install (recommended — adds 3D visualization, trimesh, networkx)
```
pip install welleng[easy]
```

### Full install (adds mesh collision detection — requires compiled dependencies)

First install the compiled dependencies. On Ubuntu:
```terminal
sudo apt-get update
sudo apt-get install libeigen3-dev libccd-dev octomap-tools
```
On macOS, use `brew`. On Windows, follow the [FCL install instructions](https://github.com/flexible-collision-library/fcl/blob/master/INSTALL). Then:
```terminal
pip install welleng[all]
```

### Developer install

The project uses [uv](https://github.com/astral-sh/uv) for dependency management:
```terminal
git clone https://github.com/jonnymaserati/welleng.git
cd welleng
uv sync --all-extras
```

Or with plain pip:
```terminal
pip install -e .[all]
```

### Windows
On Windows, `pip install welleng` should work for the default and easy installs. For the full install with mesh collision detection, follow the [FCL install instructions](https://github.com/flexible-collision-library/fcl/blob/master/INSTALL) to set up the compiled dependencies first.

### Colaboratory

For Google Colab, install dependencies with:
```python
!apt-get install -y libeigen3-dev libccd-dev octomap-tools
!pip install welleng[easy] plotly
```

The VTK-based 3D viewer doesn't work in Colab, but plotly does. Here's a quick example:

```python
import welleng as we
import plotly.graph_objects as go

# create a survey
s = we.survey.Survey(
    md=[0., 500., 2000., 5000.],
    inc=[0., 0., 30., 90],
    azi=[0., 0., 30., 90.]
)

# interpolate every 30 m
s_interp = s.interpolate_survey(step=30)

fig = go.Figure()
fig.add_trace(go.Scatter3d(
    x=s_interp.e, y=s_interp.n, z=s_interp.tvd,
    mode='lines', name='interpolated'
))
fig.add_trace(go.Scatter3d(
    x=s.e, y=s.n, z=s.tvd,
    mode='markers', marker=dict(color='red'), name='survey stations'
))
fig.update_scenes(zaxis_autorange="reversed")
fig.show()
```

## Quick Start

Build a pair of well trajectories, compute error ellipses and clearance, and visualize (requires `pip install welleng[all]` for mesh clearance and visualization):

```python
import welleng as we

# construct well paths
connector_reference = we.survey.from_connections(
    we.connector.Connector(
        pos1=[0., 0., 0.], inc1=0., azi1=0.,
        pos2=[-100., 0., 2000.], inc2=90, azi2=60,
    ),
    step=50
)
connector_offset = we.survey.from_connections(
    we.connector.Connector(
        pos1=[0., 0., 0.], inc1=0., azi1=225.,
        pos2=[-280., -600., 2000.], inc2=90., azi2=270.,
    ),
    step=50
)

# create surveys with error models
survey_reference = we.survey.Survey(
    md=connector_reference.md,
    inc=connector_reference.inc_deg,
    azi=connector_reference.azi_grid_deg,
    header=we.survey.SurveyHeader(name="reference", azi_reference="grid"),
    error_model='ISCWSA MWD Rev4'
)
survey_offset = we.survey.Survey(
    md=connector_offset.md,
    inc=connector_offset.inc_deg,
    azi=connector_offset.azi_grid_deg,
    start_nev=[100., 200., 0.],
    header=we.survey.SurveyHeader(name="offset", azi_reference="grid"),
    error_model='ISCWSA MWD Rev4'
)

# build well meshes
mesh_reference = we.mesh.WellMesh(survey_reference)
mesh_offset = we.mesh.WellMesh(survey_offset)

# calculate clearance
clearance_ISCWSA = we.clearance.IscwsaClearance(survey_reference, survey_offset)
clearance_mesh = we.clearance.MeshClearance(survey_reference, survey_offset, sigma=2.445)

# print minimum SF
print(f"Min SF (ISCWSA): {min(clearance_ISCWSA.sf):.2f}")
print(f"Min SF (mesh):   {min(clearance_mesh.sf):.2f}")

# visualize
lines = we.visual.get_lines(clearance_mesh)
plot = we.visual.Plotter()
plot.add(mesh_reference, c='red')
plot.add(mesh_offset, c='blue')
plot.add(lines)
plot.show()
plot.close()
```

This results in a quick, interactive visualization of the well meshes. What's interesting about these results is that the ISCWSA method does not explicitly detect a collision in this scenario whereas the mesh method does.

![image](https://user-images.githubusercontent.com/41046859/102106351-c0dd1a00-3e30-11eb-82f0-a0454dfce1c6.png)

For more examples, including how to build a well trajectory by joining up a series of sections created with the `welleng.connector` module (see pic below), check out the [examples] and follow the [jonnymaserati] blog.

![image](https://user-images.githubusercontent.com/41046859/102206410-d56ef000-3ecc-11eb-9f1a-b2a6b45fe479.png)

Well trajectory generated by [build_a_well_from_sections.py]

It's possible to generate data for visualizing well trajectories with [welleng], as can be seen with the rendered scenes below.
![image](https://user-images.githubusercontent.com/41046859/97724026-b78c2e00-1acc-11eb-845d-1220219843a5.png)
ISCWSA Standard Set of Well Paths

The ISCWSA standard set of well paths for evaluating clearance scenarios have been rendered in [blender] above. See the [examples] for the code used to generate a [volve] scene, extracting the data from the [volve] EDM.xml file.

## Citation

**Author:** Jonathan Corcutt — Corcutt Beheer B.V., Wassenaar, Netherlands · ORCID [0009-0008-1953-7760](https://orcid.org/0009-0008-1953-7760).

If welleng supports your work, please cite the **software** (the concept DOI always resolves to the latest version):

> Corcutt, J. *welleng: open-source well-engineering tools.* Zenodo. <https://doi.org/10.5281/zenodo.20968887>

```bibtex
@software{corcutt_welleng,
  author    = {Corcutt, Jonathan},
  title     = {welleng: open-source well-engineering tools},
  publisher = {Zenodo},
  doi       = {10.5281/zenodo.20968887},
  url       = {https://doi.org/10.5281/zenodo.20968887}
}
```

If your work relies on the **gyro error-model validation** specifically, please also cite:

> Corcutt, J. (2026). *Reproducing the ISCWSA Gyro Error-Model Test Cases: Implementation Clarifications, Reference-Data Inconsistencies, and an Open-Source Reference Implementation.* Zenodo. <https://doi.org/10.5281/zenodo.20940514>

```bibtex
@misc{corcutt2026gyro,
  author    = {Corcutt, Jonathan},
  title     = {Reproducing the {ISCWSA} Gyro Error-Model Test Cases: Implementation Clarifications, Reference-Data Inconsistencies, and an Open-Source Reference Implementation},
  year      = {2026},
  publisher = {Zenodo},
  doi       = {10.5281/zenodo.20940514},
  url       = {https://doi.org/10.5281/zenodo.20940514}
}
```

If your work uses the **anti-collision (exact Mahalanobis separation factor) method**, please also cite:

> Corcutt, J. (2026). *Making the Exact Wellbore Anti-Collision Boundary Practical: an Efficient, Validated, Open Implementation, and the Cost of the Separation-Rule Approximation.* Zenodo. <https://doi.org/10.5281/zenodo.20976871>

```bibtex
@misc{corcutt2026anticollision,
  author    = {Corcutt, Jonathan},
  title     = {Making the Exact Wellbore Anti-Collision Boundary Practical: an Efficient, Validated, Open Implementation, and the Cost of the Separation-Rule Approximation},
  year      = {2026},
  publisher = {Zenodo},
  doi       = {10.5281/zenodo.20976871},
  url       = {https://doi.org/10.5281/zenodo.20976871}
}
```

If your work uses the **analytical curve-hold-curve point-to-target solver** (`welleng.sawaryn_analytical`), please also cite:

> Corcutt, J. (2026). *An Open, Vectorized Closed-Form Solver for the 3D Curve-Hold-Curve Point-to-Target Problem.* Zenodo. <https://doi.org/10.5281/zenodo.21130978>

```bibtex
@misc{corcutt2026clc,
  author    = {Corcutt, Jonathan},
  title     = {An Open, Vectorized Closed-Form Solver for the 3D Curve-Hold-Curve Point-to-Target Problem},
  year      = {2026},
  publisher = {Zenodo},
  doi       = {10.5281/zenodo.21130978},
  url       = {https://doi.org/10.5281/zenodo.21130978}
}
```

If your work uses the **kick-tolerance engine** (`welleng.kick_tolerance`), please also cite:

> Corcutt, J. (2026). *Kick tolerance over the whole path of the bubble: derivation and comparison with published methods.* Zenodo. <https://doi.org/10.5281/zenodo.21412387>

```bibtex
@misc{corcutt2026kicktolerance,
  author    = {Corcutt, Jonathan},
  title     = {Kick tolerance over the whole path of the bubble: derivation and comparison with published methods},
  year      = {2026},
  publisher = {Zenodo},
  doi       = {10.5281/zenodo.21412387},
  url       = {https://doi.org/10.5281/zenodo.21412387}
}
```

If your work relies on the **ISCWSA extended-course-length (XCL) own-only recast**, please also cite:

> Corcutt, J. (2026). *The ISCWSA Extended-Course-Length Error as an Own-Only Angle Error: Reconciling the Position-Direct Form with the Standard Measurement-Error Architecture (Monte-Carlo-Consistent; a One-Field OSDU Schema Change).* Zenodo. <https://doi.org/10.5281/zenodo.21901641>

```bibtex
@misc{corcutt2026xcl,
  author    = {Corcutt, Jonathan},
  title     = {The {ISCWSA} Extended-Course-Length Error as an Own-Only Angle Error: Reconciling the Position-Direct Form with the Standard Measurement-Error Architecture},
  year      = {2026},
  publisher = {Zenodo},
  doi       = {10.5281/zenodo.21901641},
  url       = {https://doi.org/10.5281/zenodo.21901641}
}
```

If your work uses the **tortuosity index** (`welleng.survey` TI/MTI), please also cite:

> Corcutt, J. (2026). *A Note on the Well Trajectory Tortuosity Index: Non-Independence of the Inclination–Azimuth Combination, and a Dimensionless Form.* Zenodo. <https://doi.org/10.5281/zenodo.21206270>

```bibtex
@misc{corcutt2026tortuosity,
  author    = {Corcutt, Jonathan},
  title     = {A Note on the Well Trajectory Tortuosity Index: Non-Independence of the Inclination--Azimuth Combination, and a Dimensionless Form},
  year      = {2026},
  publisher = {Zenodo},
  doi       = {10.5281/zenodo.21206270},
  url       = {https://doi.org/10.5281/zenodo.21206270}
}
```

If your work concerns **survey resolution, survey frequency, or torque-and-drag model fidelity**, please also cite:

> Corcutt, J. (2026). *Survey Resolution — Not Survey Frequency or Model Order — Bounds Trajectory-Derived Fidelity: a worked, self-correcting note.* Zenodo. <https://doi.org/10.5281/zenodo.21906319>

```bibtex
@misc{corcutt2026surveyresolution,
  author    = {Corcutt, Jonathan},
  title     = {Survey Resolution --- Not Survey Frequency or Model Order --- Bounds Trajectory-Derived Fidelity: a worked, self-correcting note},
  year      = {2026},
  publisher = {Zenodo},
  doi       = {10.5281/zenodo.21906319},
  url       = {https://doi.org/10.5281/zenodo.21906319}
}
```

If your work uses the **overlapping-survey combination and forward-carry** methods (`welleng.combination`), please also cite:

> Corcutt, J. (2026). *Combining and Forward-Carrying Overlapping Wellbore Surveys: An Open Implementation Demonstrated on Public Volve Data.* Zenodo. <https://doi.org/10.5281/zenodo.22080773>

```bibtex
@misc{corcutt2026combination,
  author    = {Corcutt, Jonathan},
  title     = {Combining and Forward-Carrying Overlapping Wellbore Surveys: An Open Implementation Demonstrated on Public Volve Data},
  year      = {2026},
  publisher = {Zenodo},
  doi       = {10.5281/zenodo.22080773},
  url       = {https://doi.org/10.5281/zenodo.22080773}
}
```

If your work uses the **exact continuous interior covariance** (`ErrorModel.cov_nev_at`), please also cite:

> Corcutt, J. (2026). *An Exact Continuous Interior Ellipse of Uncertainty for Minimum-Curvature Wellbore Surveys.* Zenodo. <https://doi.org/10.5281/zenodo.22232546>

```bibtex
@misc{corcutt2026interior,
  author    = {Corcutt, Jonathan},
  title     = {An Exact Continuous Interior Ellipse of Uncertainty for Minimum-Curvature Wellbore Surveys},
  year      = {2026},
  publisher = {Zenodo},
  doi       = {10.5281/zenodo.22232546},
  url       = {https://doi.org/10.5281/zenodo.22232546}
}
```

If your work concerns **the survey error model's position sensitivities on the minimum-curvature basis**, please also cite:

> Corcutt, J. (2026). *Minimum-Curvature Position Sensitivities for the Wellbore Survey Error Model.* Zenodo. <https://doi.org/10.5281/zenodo.24721741>

```bibtex
@misc{corcutt2026mcsensitivities,
  author    = {Corcutt, Jonathan},
  title     = {Minimum-Curvature Position Sensitivities for the Wellbore Survey Error Model},
  year      = {2026},
  publisher = {Zenodo},
  doi       = {10.5281/zenodo.24721741},
  url       = {https://doi.org/10.5281/zenodo.24721741}
}
```

If your work concerns **relative position uncertainty at a side-track**, please also cite:

> Corcutt, J. (2026). *Relative Position Uncertainty at a Wellbore Side-Track: Correlation, Kick-Off Depth and Covariance.* Zenodo. <https://doi.org/10.5281/zenodo.24721737>

```bibtex
@misc{corcutt2026sidetrack,
  author    = {Corcutt, Jonathan},
  title     = {Relative Position Uncertainty at a Wellbore Side-Track: Correlation, Kick-Off Depth and Covariance},
  year      = {2026},
  publisher = {Zenodo},
  doi       = {10.5281/zenodo.24721737},
  url       = {https://doi.org/10.5281/zenodo.24721737}
}
```

If your work concerns **wellbore collision probability**, please also cite:

> Corcutt, J. (2026). *Aggregating Wellbore Collision Probability Along the Hole: Correlated Survey Errors and the Limits of Per-Station Accumulation.* Zenodo. <https://doi.org/10.5281/zenodo.24876928>

```bibtex
@misc{corcutt2026poc,
  author    = {Corcutt, Jonathan},
  title     = {Aggregating Wellbore Collision Probability Along the Hole: Correlated Survey Errors and the Limits of Per-Station Accumulation},
  year      = {2026},
  publisher = {Zenodo},
  doi       = {10.5281/zenodo.24876928},
  url       = {https://doi.org/10.5281/zenodo.24876928}
}
```

If your work concerns **the error model near vertical, or its error terms written in the borehole frame**, please also cite:

> Corcutt, J. (2026). *The ISCWSA Error Model Without Singularities: Error Terms as Rotations of the Borehole Frame.* Zenodo. <https://doi.org/10.5281/zenodo.25072984>

```bibtex
@misc{corcutt2026boreholeframe,
  author    = {Corcutt, Jonathan},
  title     = {The {ISCWSA} Error Model Without Singularities: Error Terms as Rotations of the Borehole Frame},
  year      = {2026},
  publisher = {Zenodo},
  doi       = {10.5281/zenodo.25072984},
  url       = {https://doi.org/10.5281/zenodo.25072984}
}
```

**Built on:** welleng stands on NumPy, SciPy, pandas, trimesh, FCL and more, and implements published methods (ISCWSA, Brooks, Sawaryn, …) — see [CITATIONS.md](CITATIONS.md) for the dependency and method references to credit.

## License

[Apache 2.0](LICENSE)

Please note the terms of the license. Although this software endeavors to be accurate, it should not be used as is for real wells. If you want a production version or wish to develop this software for a particular application, then please get in touch with [jonnycorcutt], but the intent of this library is to assist development.

[//]: # (These are reference links used in the body of this note and get stripped out when the markdown processor does its job.)

   [jonnycorcutt]: <mailto:jonnycorcutt@gmail.com>
   [welleng]: <https://github.com/jonnymaserati/welleng>
   [Flexible Collision Library]: <https://github.com/flexible-collision-library/fcl>
   [trimesh]: <https://github.com/mikedh/trimesh>
   [python-fcl]: <https://github.com/BerkeleyAutomation/python-fcl>
   [vedo]: <https://github.com/marcomusy/vedo>
   [numpy]: <https://numpy.org/>
   [scipy]: <https://www.scipy.org/>
   [examples]: <https://github.com/jonnymaserati/welleng/tree/main/examples>
   [blender]: <https://www.blender.org/>
   [volve]: <https://www.equinor.com/en/how-and-why/digitalisation-in-our-dna/volve-field-data-village-download.html>
   [ISCWSA]: <https://www.iscwsa.net/>
   [build_a_well_from_sections.py]: <https://github.com/jonnymaserati/welleng/tree/main/examples/build_a_well_from_sections.py>
   [jonnymaserati]: <https://jonnymaserati.github.io/>
   [documentation]: <https://jonnymaserati.github.io/welleng/>
