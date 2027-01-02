"""Parallel-paths conformance harness — legacy hand-coded vs JSON+interpreter.

For one OWSG-converted JSON tool model, runs every term that exists in
*both* the legacy welleng dispatcher (``tool_errors.py`` function table)
and the new JSON path (interpreter against the JSON's formula strings),
on a shared welleng Survey, and reports per-term per-station agreement.

A clean run on every shared term across every model is the
quantitative foundation of the "welleng is the conformance suite for
the ISCWSA JSON schema" claim. Discrepancies are findings: each is
either a converter defect or a genuine divergence in the published
model, and both need resolving rather than tolerancing away.
"""

from __future__ import annotations

import json
from dataclasses import dataclass
from pathlib import Path
from typing import Any

import numpy as np
import welleng as we

from .interpreter import evaluate_formula
from .propagation import propagation_mode
from . import tool_errors as TE


# OWSG xlsx publishes magnitudes in their declared natural unit
# (deg, deg/hr, m, ...). welleng's downstream propagation expects SI
# base units (rad, rad/hr, m, ...). Apply the conversion at the
# comparison boundary so legacy YAML magnitudes (which are stored
# pre-converted to SI) and JSON magnitudes (which are NOT) compare
# apples-to-apples. Mirrors the table in tool_errors.py.
_MAG_UNIT_TO_BASE = {
    "m": 1.0, "1/m": 1.0, "nT": 1.0, "m/s2": 1.0, "rad": 1.0,
    "deg": np.pi / 180.0,
    "deg/hr": np.pi / 180.0,
    "deg/nT": np.pi / 180.0,
    "-": 1.0, "": 1.0,
}


@dataclass
class TermResult:
    """One row of the agreement matrix."""
    name: str
    legacy_function: str | None
    legacy_available: bool
    interp_available: bool
    max_abs_diff: float
    max_rel_diff: float
    n_stations: int
    note: str = ""


def _bindings_from_survey(survey) -> dict[str, Any]:
    """Variable namespace for formula evaluation. Raises ``ValueError`` where
    the survey header has no field strength."""
    if not TE.is_field_strength(survey.header.b_total):
        raise ValueError(
            f"the survey header's b_total is {survey.header.b_total!r}; it is "
            "the total field strength in nT, above zero")
    md = np.asarray(survey.md, dtype=float)
    inc = np.asarray(survey.inc_rad, dtype=float)
    azt = np.asarray(survey.azi_true_rad, dtype=float)
    azm = np.asarray(survey.azi_mag_rad, dtype=float)
    azg = np.asarray(survey.azi_grid_rad, dtype=float)

    # Previous-station arrays (padded so station 0's "...Prev" equals its own value;
    # the cross-station terms that consume them gate or zero station 0). Without
    # these the XCL (XCLA/XCLH) and extended-misalignment (XYM3E/XYM4E) formulas
    # raise and were bucketed as a schema gap -- binding them lets the conformance
    # matrix actually cross-check those terms against the legacy path, matching what
    # tool_errors._call_interpreter binds in production.
    def _prev(a):
        return np.concatenate(([a[0]], a[:-1]))

    return {
        "MD": md, "Inc": inc, "AzT": azt, "AzM": azm, "Az": azg,
        "MDPrev": _prev(md), "IncPrev": _prev(inc),
        "AzTPrev": _prev(azt), "AzMPrev": _prev(azm), "AzPrev": _prev(azg),
        "TVD": np.asarray(survey.tvd, dtype=float),
        "Gfield": float(survey.header.G),
        "GField": float(survey.header.G),   # casing alias (ABIXY formulas use GField)
        "Dip": float(survey.header.dip),
        "BField": float(survey.header.b_total),
        "Bfield": float(survey.header.b_total),   # casing alias (MFI formulas use Bfield)
        "EarthRate": 7.292115e-5 * 3600.0,  # rad/hr; Definition Rev 5.13 s4.3
        "Latitude": np.radians(float(survey.header.latitude or 0.0)),
        "RAD": np.pi / 180.0,             # used in some singularity formulas
    }


class _ShimError:
    """Stand-in that captures the e_DIA array each legacy weight function
    passes downstream to ``Error._generate_error``.

    Every other attribute (``survey_rad``, ``drdp``, ``_e_NEV``,
    ``error_model``, ...) is read from a real ``ErrorModel`` on the same
    survey, so the weight functions that build a vertical-hole branch run as
    in production instead of raising here and reading as "no legacy weight
    function".
    """
    def __init__(self, survey, model):
        self._model = model
        self._captured: dict[str, np.ndarray] = {}

    def __getattr__(self, name):
        return getattr(self._model, name)

    def _generate_error(self, code, e_DIA, *args, **kwargs):
        self._captured[code] = e_DIA
        return self._model._generate_error(code, e_DIA, *args, **kwargs)


def _legacy_eval_term(term_name: str, legacy_func_name: str, mag_si: float,
                      prop_mode: str, survey, model,
                      **kwargs) -> np.ndarray | None:
    """Look the legacy weight function up by name and call it.

    ``mag_si`` is already scaled to SI base units (the legacy functions
    in ``tool_errors.py`` were written assuming SI inputs because the
    YAML stores magnitudes pre-converted to rad / rad/hr).
    """
    func = getattr(TE, legacy_func_name, None)
    if func is None:
        return None
    shim = _ShimError(survey, model)
    try:
        func(term_name, shim, mag=mag_si, propagation=prop_mode, NEV=True, **kwargs)
    except Exception:
        return None
    return shim._captured.get(term_name)


def _interp_eval_term(term: dict, mag_si: float, survey, bindings: dict) -> np.ndarray:
    """Evaluate the JSON term's three formula axes against the survey.

    ``mag_si`` is already scaled to SI base units so the resulting
    e_DIA matches what the legacy path produces.
    """
    n = len(survey.md)
    # Some formulas (e.g. XCLA's /Sin(Inc)) are singular at the vertical station; the
    # harness evaluates them anyway (the production path gates / SING-substitutes
    # there). Suppress the divide warnings -- the values are exact away from the
    # singularity, and irrelevant for the NO_LEGACY cross-station terms.
    with np.errstate(divide="ignore", invalid="ignore"):
        d = evaluate_formula(term["depth_formula"], bindings)
        i = evaluate_formula(term["inclination_formula"], bindings)
        a = evaluate_formula(term["azimuth_formula"], bindings)
    d = np.broadcast_to(np.asarray(d, dtype=float), (n,))
    i = np.broadcast_to(np.asarray(i, dtype=float), (n,))
    a = np.broadcast_to(np.asarray(a, dtype=float), (n,))
    return np.column_stack([d, i, a]) * mag_si


def compare_model(json_path: str, survey, *,
                  rtol: float = 1e-9, atol: float = 1e-12) -> list[TermResult]:
    """Run a parallel-paths comparison on every term in the JSON model.

    Returns one ``TermResult`` per term. Terms that don't have a legacy
    weight function in welleng's dispatcher are still included with
    ``legacy_available=False`` -- the absence is itself a finding (it
    means welleng has no implementation yet, or the term was added in
    a tool model variant we haven't built coverage for).
    """
    with open(json_path) as f:
        model = json.load(f)
    bindings = _bindings_from_survey(survey)
    # Surface the JSON parameters block (XCLTortuosity, per-tool gyro constants, ...)
    # into the formula bindings so weight functions referencing them resolve instead
    # of throwing (the silent-zero gap). See ERROR_MODEL_ENGINE.md S8.
    for _pk, _pv in (model.get("parameters") or {}).items():
        if isinstance(_pv, (int, float)):
            bindings[_pk] = float(_pv)
    n = len(survey.md)
    from ..error import ErrorModel
    reference = ErrorModel(survey, error_model="ISCWSA MWD Rev5.11")
    # Stations where the weight functions are singular (inc below the vertical
    # limit): the legacy functions zero e_DIA there and substitute in NEV, the
    # formulas divide by sin(inc). e_DIA is compared at every other station.
    regular = np.asarray(survey.inc_rad) >= survey.header.vertical_inc_limit

    # The XCL weight functions take the model's tortuosity as a keyword.
    legacy_kwargs = (
        {"tortuosity": bindings["XCLTortuosity"]} if "XCLTortuosity" in bindings else {}
    )

    results: list[TermResult] = []
    for term in model["terms"]:
        name = term["name"]
        mag = float(term["value"])
        unit = term.get("units") or term.get("unit") or "-"
        scale = _MAG_UNIT_TO_BASE.get(unit, 1.0)
        mag_si = mag * scale
        prop_mode = propagation_mode(term["propagation_mode"], name)
        # Prefer the OWSG-stamped weight-function name (column 'Wt.Fn.'
        # from the source xlsx); fall back to deriving from the term
        # code (Code -> Wt.Fn. equivalence holds for most simple terms).
        wt_fn = term.get("x_owsg_weight_function") or name
        legacy_fn_name = wt_fn.replace("-", "_")

        try:
            interp_eDIA = _interp_eval_term(term, mag_si, survey, bindings)
            interp_ok = True
        except Exception as exc:
            results.append(TermResult(
                name=name, legacy_function=legacy_fn_name,
                legacy_available=False, interp_available=False,
                max_abs_diff=float("nan"), max_rel_diff=float("nan"),
                n_stations=n, note=f"interpreter error: {exc}",
            ))
            continue

        legacy_eDIA = _legacy_eval_term(
            name, legacy_fn_name, mag_si, prop_mode, survey, reference,
            **legacy_kwargs,
        )
        if legacy_eDIA is None:
            results.append(TermResult(
                name=name, legacy_function=legacy_fn_name,
                legacy_available=False, interp_available=interp_ok,
                max_abs_diff=float("nan"), max_rel_diff=float("nan"),
                n_stations=n, note="no legacy weight function in tool_errors.py",
            ))
            continue

        diff = np.abs(legacy_eDIA - interp_eDIA)[regular]
        denom = np.maximum(np.abs(legacy_eDIA[regular]), 1e-30)
        rel = diff / denom
        results.append(TermResult(
            name=name, legacy_function=legacy_fn_name,
            legacy_available=True, interp_available=interp_ok,
            max_abs_diff=float(diff.max()),
            max_rel_diff=float(rel.max()),
            n_stations=n,
        ))
    return results


# ---------------------------------------------------------------------------
# Standard test survey + CLI
# ---------------------------------------------------------------------------


def standard_test_survey():
    """ISCWSA Test Well 1 with the standard environmental setup."""
    here = Path(__file__).parent
    json_path = here.parent.parent / "tests" / "test_data" / "error_mwdrev5_1_iscwsa_data.json"
    with open(json_path) as f:
        d = json.load(f)
    h = d["header"]
    sv = d["survey"]
    sh = we.survey.SurveyHeader(
        name="iscwsa-test-1",
        latitude=h["latitude"], b_total=h["b_total"],
        dip=np.degrees(h["dip"]), declination=np.degrees(h["declination"]),
        convergence=np.degrees(h.get("convergence", 0.0)),
        G=h["G"], azi_reference=h["azi_reference"],
    )
    # NB: the JSON stores inc/azi already in DEGREES (max 90 / 75); only the
    # header angles (dip/declination/convergence) are radians. Do NOT apply
    # np.degrees() to inc/azi -- an earlier version did, producing a 90-RADIAN
    # well. The conformance harness still passed because it only compares the
    # interpreter vs legacy paths on the same survey (any common scale error
    # cancels), but the well was physically nonsensical and never exercised
    # the vertical-hole singular branch (no station had inc < 0.0001 deg).
    return we.survey.Survey(
        md=np.array(sv["md"]),
        inc=np.array(sv["inc"]),
        azi=np.array(sv["azi"]),
        header=sh,
    )


def _classify(r: TermResult) -> str:
    if not r.interp_available:
        return "INTERP_FAILED"
    if not r.legacy_available:
        return "NO_LEGACY"
    if r.max_abs_diff < 1e-10:
        return "MATCH"
    if r.max_abs_diff < 1e-6:
        return "NEAR_MATCH"
    return "DIFFER"


def _print_one_model(json_path: str, results: list[TermResult]) -> dict[str, int]:
    print(f"\n--- {Path(json_path).name} ---")
    print(f"  {'term':<14s}  {'wt fn':<14s}  {'verdict':<22s}  "
          f"{'max |Δ|':>10s}  {'note':<55s}")
    counts: dict[str, int] = {}
    for r in results:
        c = _classify(r)
        counts[c] = counts.get(c, 0) + 1
        max_abs = "n/a" if c in ("INTERP_FAILED", "NO_LEGACY") else f"{r.max_abs_diff:.2e}"
        print(f"  {r.name:<14s}  {r.legacy_function or '-':<14s}  "
              f"{c:<22s}  {max_abs:>10s}  {r.note[:55] if r.note else ''}")
    summary = "  ".join(f"{k}={v}" for k, v in counts.items())
    print(f"  > {summary}  (of {len(results)} terms)")
    return counts


def main() -> None:
    import argparse
    p = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    p.add_argument(
        "--json",
        help="single ISCWSA JSON tool model to compare against legacy welleng",
    )
    p.add_argument(
        "--summary", action="store_true",
        help="run across the canonical ISCWSA Rev 5.11 + 3 gyro tools and "
             "report the aggregate coverage matrix",
    )
    args = p.parse_args()

    survey = standard_test_survey()
    print(f"Survey: ISCWSA Test Well 1, {len(survey.md)} stations")

    if not args.summary and not args.json:
        args.summary = True

    if args.summary:
        # The four canonical tool models: one MWD (Rev 5.11), three gyro
        # variants (stationary, mixed, gyro-MWD). These are the gating
        # set for the conformance harness's "robust story".
        models = [
            "owsg_a/MWD+SRGM.json",      # ISCWSA MWD Rev 5.11 canonical
            "owsg_a/GYRO-NS.json",       # north-seeking gyro (stationary)
            "owsg_a/GYRO-NS-CT.json",    # mixed stationary + continuous
            "owsg_a/GYRO-MWD.json",      # gyro-MWD hybrid
        ]
        json_root = Path(__file__).parent / "iscwsa_json"
        agg: dict[str, int] = {}
        per_model: list[tuple[str, dict[str, int]]] = []
        # Track unique findings (term, error message) so the post can
        # quote each gap once even if it appears across multiple tools.
        findings: dict[str, list[str]] = {}
        for rel in models:
            path = str(json_root / rel)
            results = compare_model(path, survey)
            counts = _print_one_model(path, results)
            per_model.append((rel, counts))
            for k, v in counts.items():
                agg[k] = agg.get(k, 0) + v
            for r in results:
                if not r.interp_available and r.note:
                    findings.setdefault(r.note, []).append(f"{rel}::{r.name}")

        print("\n" + "=" * 80)
        print("AGGREGATE COVERAGE MATRIX")
        print("=" * 80)
        print(f"  {'tool':<32s}  MATCH  NEAR  DIFFER  INTERP_FAIL  NO_LEGACY  TOTAL")
        for rel, c in per_model:
            tot = sum(c.values())
            print(f"  {Path(rel).stem:<32s}  "
                  f"{c.get('MATCH', 0):>5d}  "
                  f"{c.get('NEAR_MATCH', 0):>4d}  "
                  f"{c.get('DIFFER', 0):>6d}  "
                  f"{c.get('INTERP_FAILED', 0):>11d}  "
                  f"{c.get('NO_LEGACY', 0):>9d}  "
                  f"{tot:>5d}")
        total = sum(agg.values())
        print(f"  {'TOTAL':<32s}  "
              f"{agg.get('MATCH', 0):>5d}  "
              f"{agg.get('NEAR_MATCH', 0):>4d}  "
              f"{agg.get('DIFFER', 0):>6d}  "
              f"{agg.get('INTERP_FAILED', 0):>11d}  "
              f"{agg.get('NO_LEGACY', 0):>9d}  "
              f"{total:>5d}")

        if findings:
            print("\n" + "=" * 80)
            print("INTERPRETER-FAILURE FINDINGS (schema gaps surfaced)")
            print("=" * 80)
            for note, where in sorted(findings.items()):
                print(f"\n  [{note}]")
                for w in where[:8]:
                    print(f"    {w}")
                if len(where) > 8:
                    print(f"    ... and {len(where) - 8} more")
        return

    results = compare_model(args.json, survey)
    _print_one_model(args.json, results)


if __name__ == "__main__":
    main()
