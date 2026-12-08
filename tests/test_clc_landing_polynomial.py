"""Line landing (Sawaryn 2021, Appendix C) solved as an explicit polynomial.

``solve_clc_landing`` forms the biarc condition ``c0 = 0`` on the landing line
as a degree-10 polynomial in the along-line coordinate ``s = k + eps4``
(generated module ``welleng._landing_c0_poly``) and takes its roots as
companion-matrix eigenvalues. These tests pin:

(a) the generated coefficients reproduce ``c0`` exactly (symbolic residual 0),
    both in ``s`` and, after substitution, in the published ``k`` form;
(b) a near-parallel line passing ~1 cm from the kickoff point, where all ten
    roots crowd together, is solved to the constructed landing;
(c) on well-conditioned scenes the roots equal those of the bracketing-scan
    formulation (kept below as a reference oracle);
(d) every returned landing is a genuine biarc: arcs built from
    ``(alpha1, alpha2, k)`` reach ``p0 + k t4`` with tangent ``t4``.
"""
import numpy as np
import sympy as sp
from scipy.optimize import brentq

from welleng._landing_c0_poly import landing_c0_poly
from welleng.sawaryn_analytical import (
    _LANDING_CLOSURE_TOL,
    _eq15_coeff,
    _eq15_coeffs,
    _landing_closure,
    solve_clc_landing,
    subtended_angles,
    tangent,
)


# ---------------------------------------------------------------- (a) SymPy
def test_landing_c0_polynomial_sympy_derivation():
    s, k, m, h2, w, R1, R2, e1, e4, q0 = sp.symbols('s k m h2 w R1 R2 e1 e4 q0')
    mu = 1 - w
    poly = sum(c * s**n for n, c in enumerate(landing_c0_poly(m, h2, w, R1, R2)))
    # in s: eta4 = s, psi2 = h2 + s^2, eta1 = m + mu*s
    ref_s = _eq15_coeff(0, h2 + s**2, m + mu * s, s, mu, R1, R2)
    assert sp.expand(poly - ref_s) == 0
    # in k (Appendix C): eta1 = e1 + mu k, eta4 = e4 + k, psi2 = q0 + 2 e4 k + k^2,
    # with s = k + e4, h2 = q0 - e4^2, m = e1 - mu e4.
    ref_k = _eq15_coeff(0, q0 + 2 * e4 * k + k**2, e1 + mu * k, e4 + k, mu, R1, R2)
    sub = poly.subs({s: k + e4, h2: q0 - e4**2, m: e1 - mu * e4}, simultaneous=True)
    assert sp.expand(sub - ref_k) == 0
    assert sp.Poly(sp.expand(poly), s).degree() == 10


# ----------------------------------------------- (d) independent arc build
def _build_biarc(p1, t1, t4, a1, a2, delta, R1, R2):
    """End point and tangent of the biarc from explicit circular arcs.

    The arc plane of arc 1 is spanned by t1 and the middle tangent; the middle
    tangent is the one direction consistent with the two doglegs and the
    chord, so it is recovered from the chord and then each arc is swept
    explicitly (position = R(sin a t + (1 - cos a) n)).
    """
    T1, T2 = np.tan(a1 / 2), np.tan(a2 / 2)
    v = (delta - R1 * T1 * t1 - R2 * T2 * t4) / (R1 * T1 + R2 * T2)
    v = v / np.linalg.norm(v)
    n1 = v - np.cos(a1) * t1
    n1 /= np.linalg.norm(n1)
    pa = p1 + R1 * (np.sin(a1) * t1 + (1 - np.cos(a1)) * n1)
    ta = np.cos(a1) * t1 + np.sin(a1) * n1
    n2 = t4 - np.cos(a2) * ta
    n2 /= np.linalg.norm(n2)
    pb = pa + R2 * (np.sin(a2) * ta + (1 - np.cos(a2)) * n2)
    tb = np.cos(a2) * ta + np.sin(a2) * n2
    return pb, tb


def _assert_closes(p1, t1, p0, t4, R1, R2, sols):
    for s in sols:
        a1, a2 = s['alpha1'], s['alpha2']
        delta = s['p4'] - p1
        assert np.allclose(s['p4'], p0 + s['k'] * t4, rtol=0, atol=1e-12 * (1 + s['k']))
        assert _landing_closure(delta, t1, t4, a1, a2, R1, R2) <= _LANDING_CLOSURE_TOL
        feasible = a1 <= np.pi and a2 <= np.pi
        if feasible and np.sin(a1) > 1e-6 and np.sin(a2) > 1e-6:
            pb, tb = _build_biarc(p1, t1, t4, a1, a2, delta, R1, R2)
            assert np.linalg.norm(pb - s['p4']) <= 1e-9 * np.linalg.norm(delta)
            assert np.linalg.norm(tb - t4) <= 1e-9


# ----------------------------------------------------- (b) near-parallel
P1_353 = np.zeros(3)
T1_353 = np.array([0.0, 0.0, 1.0])
P0_353 = np.array([-0.5682776530332118, -0.48048350273871393, -126.55783245413147])
T4_353 = np.array([0.004449392130413135, 0.0037281464021266084, 0.9999831517751057])


def test_landing_near_parallel_close_pass():
    # Constructed landing: k = 130, alpha1 = 0.003, alpha2 = 0.004 rad,
    # R1 = 400, R2 = 560; mu = 1 - 1.7e-5, line passes ~1 cm from p1.
    R1, R2 = 400.0, 560.0
    allsol = solve_clc_landing(P1_353, T1_353, P0_353, T4_353, R1, R2, return_all=True)
    for s in allsol:
        r = _landing_closure(s['p4'] - P1_353, T1_353, T4_353,
                             s['alpha1'], s['alpha2'], R1, R2)
        assert r <= _LANDING_CLOSURE_TOL
    best = solve_clc_landing(P1_353, T1_353, P0_353, T4_353, R1, R2)
    assert best is not None
    assert abs(best['k'] - 130.0) < 1e-6
    assert abs(best['alpha1'] - 0.003) < 1e-9
    assert abs(best['alpha2'] - 0.004) < 1e-9
    assert allsol[0]['k'] == best['k']
    _assert_closes(P1_353, T1_353, P0_353, T4_353, R1, R2, allsol)


# ---------------------------------------------- (c) parity with the scan
def _landing_scan_reference(p1, t1, p0, t4, R1, R2):
    """Bracketing-scan landing roots (the formulation before the closed form).

    Reliable where the scan resolves the roots: tangents well apart and the
    line not grazing the kickoff point. Returns the sorted roots k.
    """
    p1, t1, p0, t4 = (np.asarray(a, float) for a in (p1, t1, p0, t4))
    mu = float(t1 @ t4)
    d0 = p0 - p1
    eps1, eps4, psi0_2 = float(d0 @ t1), float(d0 @ t4), float(d0 @ d0)

    def _c0k(k):
        psi2 = psi0_2 + 2 * eps4 * k + k * k
        L = np.sqrt(psi2)
        return _eq15_coeffs(1.0, (eps1 + mu * k) / L, (eps4 + k) / L, mu,
                            R1 / L, R2 / L)[0]

    kmax = 4.0 * (np.sqrt(psi0_2) + R1 + R2)
    ks = np.linspace(1e-6, kmax, 3000)  # grid-lint: ok replaced-scan oracle
    cv = np.array([_c0k(k) for k in ks])
    return sorted(brentq(_c0k, a, b) for a, b, ca, cb
                  in zip(ks[:-1], ks[1:], cv[:-1], cv[1:]) if ca * cb < 0)


def _rotate(x, axis, ang):
    """Rodrigues rotation of x about the unit axis by ang."""
    return (x * np.cos(ang) + np.cross(axis, x) * np.sin(ang)
            + axis * (axis @ x) * (1 - np.cos(ang)))


def _constructed_scene(p1, inc_azi, a1, phi1, a2, phi2, R1, R2, k):
    """A landing scene built forward from a known biarc.

    Arc 1 turns t1 by a1 in the plane at toolface phi1 about t1; arc 2 turns the
    middle tangent by a2 at toolface phi2. The line through the end point along
    the final tangent t4 is anchored k back: p0 = p4 - k t4.
    """
    p1 = np.asarray(p1, float)
    t1 = tangent(*inc_azi)
    ref = np.array([0.0, 0.0, 1.0]) if abs(t1[2]) < 0.9 else np.array([1.0, 0.0, 0.0])
    n1 = _rotate(np.cross(t1, ref) / np.linalg.norm(np.cross(t1, ref)), t1, phi1)
    v = np.cos(a1) * t1 + np.sin(a1) * n1
    pa = p1 + R1 * (np.sin(a1) * t1 + (1 - np.cos(a1)) * n1)
    nv = -np.sin(a1) * t1 + np.cos(a1) * n1         # in-plane unit normal at v
    n2 = _rotate(nv, v, phi2)
    t4 = np.cos(a2) * v + np.sin(a2) * n2
    p4 = pa + R2 * (np.sin(a2) * v + (1 - np.cos(a2)) * n2)
    return p1, t1, p4 - k * t4, t4


# (p1, t1 (inc, azi), a1, phi1, a2, phi2, R1, R2, k): doglegs chosen so the
# t1-t4 angle lies in 30..90 deg.
PARITY_SCENES = [
    ([0.0, 0.0, 0.0], (0, 0), 0.6, 0.3, 0.4, 0.5, 500.0, 500.0, 400.0),
    ([10.0, -20.0, 500.0], (30, 90), 0.9, 1.2, 0.5, -0.4, 600.0, 400.0, 250.0),
    ([0.0, 0.0, 1000.0], (45, 0), 0.5, 2.0, 0.8, 0.1, 350.0, 700.0, 900.0),
    ([50.0, 50.0, 200.0], (20, 200), 1.2, -1.0, 0.3, 0.7, 450.0, 450.0, 120.0),
    ([0.0, 0.0, 0.0], (10, 45), 0.4, 0.0, 0.9, 0.0, 800.0, 600.0, 1500.0),
    ([-300.0, 200.0, 2500.0], (85, 270), 0.7, 2.6, 0.6, -2.0, 300.0, 900.0, 60.0),
]


def _angle_deg(a, b):
    return np.degrees(np.arccos(np.clip(np.dot(a, b), -1, 1)))


def test_landing_parity_with_scan_reference():
    total = 0
    worst = 0.0
    for p1_, ia, a1, f1, a2, f2, R1, R2, k in PARITY_SCENES:
        p1, t1, p0, t4 = _constructed_scene(p1_, ia, a1, f1, a2, f2, R1, R2, k)
        assert 30.0 <= _angle_deg(t1, t4) <= 90.0
        sols = solve_clc_landing(p1, t1, p0, t4, R1, R2, return_all=True)
        new = sorted(s['k'] for s in sols)
        ref = _landing_scan_reference(p1, t1, p0, t4, R1, R2)
        assert len(new) == len(ref) and len(ref) > 0, (new, ref)
        for a, b in zip(new, ref):
            worst = max(worst, abs(a - b) / max(1.0, abs(b)))
        assert min(abs(q - k) for q in new) < 1e-9 * k     # the constructed root
        _assert_closes(p1, t1, p0, t4, R1, R2, sols)
        total += len(ref)
    assert total >= len(PARITY_SCENES)
    assert worst < 1e-8, worst


def test_landing_reproduces_example4_roots():
    # SPE-204111-PA Example 4: published real roots k = 37.27, 567.52.
    p1, t1 = np.array([167.78, -81.72, 3293.92]), tangent(82, 328)
    p0, t4 = np.array([0., 0., 3280.80]), tangent(90, 340)
    R = 469.94
    sols = solve_clc_landing(p1, t1, p0, t4, R, R, return_all=True)
    new = sorted(s['k'] for s in sols)
    ref = _landing_scan_reference(p1, t1, p0, t4, R, R)
    assert len(new) == len(ref) == 2
    assert np.allclose(new, ref, rtol=1e-8, atol=0)
    assert np.allclose(new, [37.27, 567.52], atol=0.01)
    _assert_closes(p1, t1, p0, t4, R, R, sols)


def test_landing_random_battery_closes():
    rng = np.random.default_rng(11)
    checked = 0
    for _ in range(60):
        p1 = rng.normal(scale=300, size=3)
        t1 = tangent(rng.uniform(5, 175), rng.uniform(0, 360))
        p0 = rng.normal(scale=300, size=3)
        t4 = tangent(rng.uniform(5, 175), rng.uniform(0, 360))
        R1, R2 = rng.uniform(200, 600), rng.uniform(200, 600)
        sols = solve_clc_landing(p1, t1, p0, t4, R1, R2, return_all=True)
        _assert_closes(p1, t1, p0, t4, R1, R2, sols)
        # every returned root also satisfies the subtended-angle quadratics
        for s in sols:
            d = s['p4'] - p1
            a1s, a2s = subtended_angles(0.0, d @ d, d @ t1, d @ t4, 0.0,
                                        float(t1 @ t4), R1, R2)
            assert a1s and a2s
        checked += len(sols)
    assert checked > 20
