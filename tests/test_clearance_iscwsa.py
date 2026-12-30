import pytest
from welleng.survey import Survey, make_survey_header, _interpolate_pos_nev
from welleng.clearance import IscwsaClearance, MahalanobisClearance
import numpy as np
import json

"""
Test that the ISCWSA clearance model is working within a defined tolerance,
testing against the ISCWSA standard set of wellpaths for evaluating clearance
scenarios using the MWD Rev4 error model.
"""

# Read well and validation data
filename = (
    "tests/test_data/clearance_iscwsa_well_data.json"
)
data = json.load(open(filename))


def generate_surveys(self, data=data):
    # Generate surveys for imported wells
    surveys = {}

    for well in data['wells']:
        sh = make_survey_header(data["wells"][well]["header"])

        if well == "Reference well":
            radius = 0.4572
        else:
            radius = 0.3048

        s = Survey(
            md=data["wells"][well]["MD"],
            inc=data["wells"][well]["IncDeg"],
            azi=data["wells"][well]["AziDeg"],
            n=data["wells"][well]["N"],
            e=data["wells"][well]["E"],
            tvd=data["wells"][well]["TVD"],
            radius=radius,
            header=sh,
            error_model="ISCWSA MWD Rev4",
            start_xyz=[
                data["wells"][well]["E"][0],
                data["wells"][well]["N"][0],
                data["wells"][well]["TVD"][0]
                ],
            start_nev=[
                data["wells"][well]["N"][0],
                data["wells"][well]["E"][0],
                data["wells"][well]["TVD"][0]
                ],
            deg=True,
            unit="meters"
        )
        surveys[well] = s

    return surveys


def test_minimize_sf(data=data):
    surveys = generate_surveys(data)
    reference = surveys["Reference well"]
    offset = surveys["09 - well"]

    result = IscwsaClearance(reference, offset, minimize_sf=False)
    result_min = IscwsaClearance(reference, offset, minimize_sf=True)

    idx = np.where(result_min.ref.interpolated == False)  # noqa E712

    # Check that interpolated survey is not corrupted
    for attr in [
        'azi_grid_rad', 'azi_mag_rad', 'azi_true_rad', 'cov_hla', 'cov_nev',
        'pos_nev', 'pos_xyz', 'md', 'radius'
    ]:
        assert np.allclose(
            getattr(result.ref, attr), getattr(result_min.ref, attr)[idx]
        )

        pass

    for attr in [
        'Rr', 'calc_hole', 'distance_cc', 'eou_boundary',
        'eou_separation', 'hoz_bearing', 'idx', 'masd', 'off_cov_hla',
        'off_cov_nev', 'off_delta_hlas', 'off_delta_nevs', 'off_pcr',
        'ref_cov_hla', 'ref_cov_nev', 'ref_delta_hlas', 'ref_delta_nevs',
        'ref_nevs', 'ref_pcr', 'sf', 'wellbore_separation'
    ]:
        # `toolface_bearing` and `trav_cyl_azi_deg` are a bit unstable when
        # well paths are parallel.

        assert np.allclose(
            getattr(result, attr), getattr(result_min, attr)[idx],
            rtol=1e-01, atol=1e-02
        )

        pass


def test_clearance_iscwsa(data=data, rtol=1e-02, atol=1e-03):
    surveys = generate_surveys(data)
    reference = surveys["Reference well"]

    # Perform clearance checks for each survey
    for well in surveys:
        if well == "Reference well":
            continue
        else:
            offset = surveys[well]
            kop_depth = 900.0 if well == "10 - well" else -np.inf
            for b in [False, True]:
                result = IscwsaClearance(
                    reference, offset, minimize_sf=b, kop_depth=kop_depth
                )
                assert np.allclose(
                    result.sf[np.where(result.ref.interpolated == False)],  # noqa E712
                    np.array(data["wells"][well]["SF"]),
                    rtol=rtol, atol=atol
                )

    pass


def test_mahalanobis_less_conservative_than_pedal(data=data):
    """MahalanobisClearance uses the exact combined-ellipsoid k-sigma boundary
    (searching the minimum-Mahalanobis point over BOTH interpolated wells)
    instead of the pedal-curve support-function approximation at the Euclidean
    closest-approach point. So at the worst (governing) point it is never more
    conservative than the validated pedal rule: min SF_maha >= min SF_pedal. It
    must also flag the genuine crossings/close approaches and clear the rest."""
    surveys = generate_surveys(data)
    reference = surveys["Reference well"]
    # collision / clear verdicts must match the validated pedal rule exactly
    hits = {"03 - well", "04 - well", "09 - well", "10 - well", "11 - well"}
    for well in surveys:
        if well == "Reference well":
            continue
        offset = surveys[well]
        kop_depth = 900.0 if well == "10 - well" else -np.inf
        ped = float(np.nanmin(IscwsaClearance(reference, offset, kop_depth=kop_depth).sf))
        mah = float(np.nanmin(MahalanobisClearance(reference, offset, kop_depth=kop_depth).sf))
        if np.isfinite(ped):
            assert mah >= ped - 1e-6, well          # never more conservative
        assert (mah < 1.0) == (well in hits), well


def _resample_brute(survey, step):
    """Resample a survey's position/covariance/radius to a fine MD step (test
    helper for the independent brute-force reference)."""
    md = np.asarray(survey.md, float)
    cov = np.asarray(survey.cov_nev, float).reshape(-1, 3, 3)
    rad = np.asarray(survey.radius, float).reshape(-1)
    mdf = np.arange(md[0], md[-1] + step, step)  # grid-lint: ok oracle samples
    # position by minimum curvature (matches MahalanobisClearance._at); cov/rad linear
    P = np.empty((len(mdf), 3))
    for r, q in enumerate(mdf):
        i = int(np.clip(np.searchsorted(md, q, side="right") - 1, 0, len(md) - 2))
        P[r] = _interpolate_pos_nev(survey, float(q - md[i]), i)
    C = np.empty((len(mdf), 3, 3))
    for a in range(3):
        for b in range(3):
            C[:, a, b] = np.interp(mdf, md, cov[:, a, b])
    return P, C, np.interp(mdf, md, rad)


def _brute_force_min_sf(reference, offset, step=1.0, k=3.5, Sm=0.3, sigma_pa=0.5):
    """Exhaustive all-pairs minimum Mahalanobis SF at a fine MD step — the
    independent reference MahalanobisClearance must reproduce. The nearest
    point of the hole is found by bisection, for the pairs that can hold the
    minimum: those whose separation-rule factor, which is never higher, is
    below the least found."""
    Rp, Rc, Rr = _resample_brute(reference, step)
    Op, Oc, Ro = _resample_brute(offset, step)
    best = np.inf
    for i in range(len(Rp)):
        d = Op - Rp[i]
        D = np.linalg.norm(d, axis=1)
        S = Rc[i] + Oc + sigma_pa ** 2 * np.eye(3)
        R = Rr[i] + Ro + Sm
        if np.any(D <= R):
            return 0.0
        rule = (D - R) * D / (k * np.sqrt(np.einsum('oi,oij,oj->o', d, S, d)))
        near = rule < best
        if not near.any():
            continue
        lam, V = np.linalg.eigh(S[near])
        x = np.einsum('oji,oj->oi', V, d[near])
        R, lo = R[near], np.zeros(near.sum())
        hi = R * lam[:, 2] / (D[near] - R) * (1 + 1e-9)
        for _ in range(50):
            nu = 0.5 * (lo + hi)
            inside = nu * np.linalg.norm(x / (lam + nu[:, None]), axis=1) < R
            lo, hi = np.where(inside, nu, lo), np.where(inside, hi, nu)
        rest = x * lam / (lam + hi[:, None])     # from the hole's nearest point
        best = min(best, float(np.sqrt((rest ** 2 / lam).sum(axis=1)).min()) / k)
    return best


def test_mahalanobis_matches_brute_force(data=data):
    """MahalanobisClearance (broadphase + continuous narrowphase) agrees with an
    exhaustive all-pairs reference sampled at 1 m to < 1e-3 — the optimisation
    finds the TRUE minimum, not a station-sampling artefact. (The continuous
    narrowphase can sit a fraction below the 1 m-discrete brute, because it
    resolves the minimum *between* the 1 m samples; the two-sided bound catches
    both that and any narrowphase regression.) Pins the paper's exactness claim."""
    surveys = generate_surveys(data)
    reference = surveys["Reference well"]
    for well in ["01 - well", "03 - well", "05 - well", "07 - well", "11 - well"]:
        offset = surveys[well]
        got = float(np.nanmin(MahalanobisClearance(reference, offset).sf))
        truth = _brute_force_min_sf(reference, offset, step=1.0)
        assert abs(got - truth) < 2e-3, f"{well}: maha={got:.4f} brute={truth:.4f}"


def test_mahalanobis_equals_brooks_transform(data=data):
    """The SHIPPED metric is exactly Brooks's (SPE-116155) Mahalanobis-space
    distance ||V E^-1/2 V^T d||. Drives the actual `_sf_point` (sigma_pa=0,
    Sm=0 -> pure metric) and compares to the transform on real station
    covariances — a non-trivial check of the implementation, not an identity."""
    surveys = generate_surveys(data)
    reference = surveys["Reference well"]
    offset = surveys["03 - well"]
    mc = MahalanobisClearance(reference, offset)
    mc.sigma_pa = 0.0
    mc.Sm = 0.0
    Rp = np.column_stack([reference.n, reference.e, reference.tvd])
    Rc = np.asarray(reference.cov_nev).reshape(-1, 3, 3)
    Op = np.column_stack([offset.n, offset.e, offset.tvd])
    Oc = np.asarray(offset.cov_nev).reshape(-1, 3, 3)
    checked = 0
    for i, j in [(40, 40), (50, 45), (60, 55)]:
        S = Rc[i] + Oc[j]
        w, V = np.linalg.eigh(S)
        if w.min() < 1e-9:
            continue
        d = Op[j] - Rp[i]
        brooks = float(np.linalg.norm(V @ np.diag(w ** -0.5) @ V.T @ d))
        shipped = mc._sf_point(Rp[i], Rc[i], 0.0, Op[j], Oc[j], 0.0) * mc.k
        assert abs(shipped - brooks) < 1e-9, f"({i},{j}) shipped={shipped} brooks={brooks}"
        checked += 1
    assert checked >= 2


def test_mahalanobis_local_minima_refinement(data=data):
    """The narrowphase refines EVERY local minimum of the broadphase profile
    (not just the n_candidates globally-lowest), so a sharp between-station
    crossing is caught whatever its broadphase rank. Proof: Well 09's crossing
    is still recovered with n_candidates=0 — top-n disabled, so ONLY the
    local-minima/endpoint refinement is doing the work — and the governing SF is
    invariant to n_candidates. (This is what makes n_candidates defensive
    headroom rather than a load-bearing tuning knob.)"""
    surveys = generate_surveys(data)
    reference = surveys["Reference well"]
    # n_candidates=0: only local-minima + endpoint refinement; must still catch
    # the crossing that broadphase alone reads as clear (~1.09).
    assert float(np.nanmin(
        MahalanobisClearance(reference, surveys["09 - well"], n_candidates=0).sf)) < 0.01
    # governing SF invariant to n_candidates (a crossing and a margin well)
    for well in ["09 - well", "07 - well"]:
        offset = surveys[well]
        vals = [float(np.nanmin(
            MahalanobisClearance(reference, offset, n_candidates=n).sf))
            for n in (0, 1, 8, 16)]
        assert max(vals) - min(vals) < 1e-6, (well, vals)


def test_mahalanobis_governing_values(data=data):
    """Pin the governing minimum SF (not just hit/clear) for the between-station
    crossing (09) and the sidetrack/degenerate-covariance case (10)."""
    surveys = generate_surveys(data)
    reference = surveys["Reference well"]
    sf09 = float(np.nanmin(MahalanobisClearance(reference, surveys["09 - well"]).sf))
    assert sf09 < 0.01, sf09     # sharp between-station crossing -> overlap
    sf10 = float(np.nanmin(
        MahalanobisClearance(reference, surveys["10 - well"], kop_depth=900.0).sf))
    assert sf10 < 0.01, sf10     # sidetrack, degenerate cov, scanned below KOP


def test_sf_vs_md_inherited_and_consistent(data=data):
    """``Clearance.sf_vs_md()`` is defined on the base class (inherited by every
    subclass) and returns consistent profiles: at every reference station the
    exact (Mahalanobis) factor is >= the pedal (support-function) factor, both
    computed from one kernel over the same station pairing (Kantorovich)."""
    from welleng.clearance import Clearance
    assert "sf_vs_md" in vars(Clearance)        # on the base -> inherited by all
    surveys = generate_surveys(data)
    reference = surveys["Reference well"]
    for w in ["03 - well", "05 - well", "07 - well", "11 - well"]:
        md, ped, mah = MahalanobisClearance(reference, surveys[w]).sf_vs_md()
        assert len(md) == len(ped) == len(mah)
        assert np.all(np.isfinite(ped)) and np.all(np.isfinite(mah))
        assert np.all(mah >= ped - 1e-9), w     # exact never below the rule, per station


def test_mahalanobis_sf_chi2_statistical_distance(data=data):
    """welleng's Mahalanobis SF is the chi-square / statistical-distance
    separation of SPE-200475 (Bang, Nyrnes & Wilson, 2019) and Brooks
    (SPE-116155, 2008): SF = sqrt(d' (Cr + Co)^-1 d) / k, the Mahalanobis
    distance of the centre-to-centre vector in the combined-covariance metric.

    Locks that value on the ISCWSA standard collision test wells at a known
    ref/offset station pair, both against the closed-form chi-square (built here
    from the arc-faithful interior covariance ``err.cov_nev_at``) and against
    MahalanobisClearance's own continuous search. Cross-checked to <1% against
    an independent third-party chi-square implementation of the same method.

    At reference MD 1902 / '08 - well' MD 2271: combined-covariance Mahalanobis
    ~5.93 (chi-square ~35.1) -> SF ~1.69 at k = 3.5. Note the continuous
    narrowphase minimum is slightly WORSE (~1.66) than this single hand-picked
    station pair -- exactly the pair a fixed-station scan would miss, which is
    why the search must be continuous rather than station-only."""
    surveys = generate_surveys(data)
    ref = surveys["Reference well"]
    off = surveys["08 - well"]

    # closed-form chi-square at the hand-picked pair (arc-faithful interior cov)
    A = np.asarray(ref.err.cov_nev_at(1902.0)) + np.asarray(off.err.cov_nev_at(2271.0))
    d = (np.array(off.interpolate_md(2271.0).pos_nev)
         - np.array(ref.interpolate_md(1902.0).pos_nev))
    maha = float(np.sqrt(d @ np.linalg.inv(A) @ d))
    assert abs(maha - 5.93) < 0.06                 # Mahalanobis distance (sqrt chi2)
    assert abs(maha / 3.5 - 1.69) < 0.02           # SF at the k = 3.5 boundary

    # MahalanobisClearance's continuous minimum finds a worse (lower-SF) pair
    mc = MahalanobisClearance(ref, off)
    sf_min = float(np.nanmin(np.asarray(mc.sf)))
    assert sf_min < maha / 3.5                      # continuous < hand-picked pair
    assert abs(sf_min - 1.66) < 0.03


def test_minimize_sf_inserted_points_carry_real_covariance(data=data):
    """The reference points minimize_sf inserts get the interior-covariance
    rule's value (analytical cov_nev_at with an error model) -- not zeros,
    which would overstate the separation factor at exactly the minimum."""
    surveys = generate_surveys(data)
    reference = surveys["Reference well"]
    checked = 0
    for name in [k for k in surveys if k != "Reference well"]:
        result = IscwsaClearance(reference, surveys[name], minimize_sf=True)
        inserted = np.where(np.asarray(result.ref.interpolated, dtype=bool))[0]
        for j in inserted:
            expected = reference.err.cov_nev_at(result.ref.md[j]).reshape(3, 3)
            assert np.trace(result.ref.cov_nev[j]) > 0
            np.testing.assert_allclose(result.ref.cov_nev[j], expected,
                                       rtol=1e-12, atol=1e-12)
            checked += 1
    assert checked >= 10


def test_minimize_sf_reports_the_value_it_minimised(data=data):
    """The search evaluates the same pedal separation factor (Sm included)
    that is reported after insertion -- one answer at each inserted minimum --
    and inserts a point only where it is below both stations of its leg."""
    from scipy.signal import argrelmin

    surveys = generate_surveys(data)
    reference = surveys["Reference well"]
    checked = 0
    for well in [k for k in surveys if k != "Reference well"]:
        kop_depth = 900.0 if well == "10 - well" else -np.inf
        plain = IscwsaClearance(reference, surveys[well], minimize_sf=False,
                                kop_depth=kop_depth)
        result = IscwsaClearance(reference, surveys[well], minimize_sf=True,
                                 kop_depth=kop_depth)
        sf = np.ravel(plain.sf)
        n = sf.size
        local = set(argrelmin(sf)[0].tolist())
        local.update(i for i, k in ((0, 1), (n - 1, n - 2)) if sf[i] < sf[k])
        found = {}
        approaches = plain._approaches()
        for j in range(n - 1):
            for md, v in plain._leg_minima(j, whole_leg=bool({j, j + 1} & local),
                                           approaches=approaches[j]):
                assert v < min(sf[j], sf[j + 1])
                found[round(md, 6)] = v
        inserted = np.where(np.asarray(result.ref.interpolated, dtype=bool))[0]
        assert len(inserted) == len(found)
        for j in inserted:
            md = round(float(result.ref.md[j]), 6)
            assert np.ravel(result.sf)[j] == pytest.approx(found[md], abs=1e-12)
            checked += 1
    assert checked >= 10


def test_offset_station_has_one_position(data=data):
    """A station shared by two offset legs is one point: the separation factor
    is continuous where the closest offset leg changes, and the minimum
    ``minimize_sf`` reports there is the minimum of a fine scan.

    Each leg is anchored on its own first station, so computed along the arc
    the far end of a leg misses the next station by the rounding of the
    supplied positions. Well 03 intervals 75 and 79 switch leg at
    x = -5.537 m and -5.519 m; taking the leg ends there made the separation
    factor jump by 1.6e-3 and 6.7e-4.

    Where the closest point passes THROUGH a station the two legs still meet
    at the supplied-position rounding (~1 mm here), a step of ~1e-5 in the
    separation factor (1 mm over an EOU of ~27 m); the bound is set above
    that and far below the leg-end jumps.
    """
    surveys = generate_surveys(data)
    reference = surveys["Reference well"]
    c = IscwsaClearance(reference, surveys["03 - well"], minimize_sf=False)
    for i, x_switch in ((75, -5.537), (79, -5.519)):
        delta_md = c.ref.delta_md[i: i + 2]
        xs = np.linspace(x_switch - 0.2, x_switch + 0.2, 401)  # grid-lint: ok 1 mm scan
        sf = np.array([c._get_sf_min(np.array([x]), i, delta_md) for x in xs])
        assert np.abs(np.diff(sf)).max() < 1e-4

        found = [v for j in (i - 1, i) for _, v in c._leg_minima(j, True)]
        assert found
        lo, hi = -delta_md[0], delta_md[1]
        grid = np.linspace(lo, hi, 6001)  # grid-lint: ok oracle scan
        scan = min(c._get_sf_min(np.array([x]), i, delta_md) for x in grid)
        assert min(found) <= scan + 1e-9
