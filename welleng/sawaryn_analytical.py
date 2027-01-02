"""
Analytical 3D Curve-Line-Curve (CLC) point-to-target solver.

An open implementation of the closed-form point-to-target solution of
Sawaryn (2021):

    Sawaryn, S. J. (2021). "A Generalized Solution to the Point-to-Target
    Problem Using the Minimum Curvature Method." SPE Drilling & Completion.
    DOI: 10.2118/204111-PA.

A CLC trajectory connects a kickoff station (position + unit tangent) to a
target station with two circular arcs (radii ``R1``, ``R2``) joined by a
straight tangent of length ``beta``. The solution is parameterised by the
tangent length and the two subtended arc angles ``alpha1``, ``alpha2``.

Eq. 15
------
The paper presents the solution two ways: the *forward* constraint equations
(Eqs. 11-13: eta1, eta4, eta14 as functions of alpha1, alpha2, beta) and the
*eliminated* implicit form (Eq. 15: a degree-10 polynomial in beta whose real
positive roots are the holds of every path). :func:`eq15` is Eq. 15 as printed.

Its coefficients in beta (``_eq15_coeffs``) were derived separately, by the
paper's own surd-elimination (Appendix B: the half-angle quadratics B-15/B-16
and the bilinear constraint B-19). They are the printed equation up to one
common factor.

``solve_clc`` finds the path of each root and reproduces Example 2 of
SPE-204111-PA. It returns every path, flat (eta14 = 0) and parallel (|mu| = 1)
pairs included, except that one with a turn beside a half turn (within about
0.1 degree of it) can be left out; ``possibly_incomplete`` is then True.
Subtended angles are the true dogleg in [0, 2*pi), so the measured depth ranks
the paths. Forward-verified solvers (``solve_clc_analytical`` scan,
``solve_clc_resultant`` per-instance resultant) are provided as cross-checks.

This supersedes the iterative scheme of Sawaryn & Thorogood (2005, "A Compendium
of Directional Calculations Based on the Minimum Curvature Method", SPE-84246-PA)
that welleng's ``Connector`` inherits.

Citation
--------
Use of this work requires citation. Cite Sawaryn (2021, SPE-204111-PA) for the
underlying mathematics, and — for any use of *this* (welleng's) implementation
or its coefficients — you must also cite
welleng (software concept DOI 10.5281/zenodo.20968887) and the welleng
analytical-CLC paper:

    Corcutt, J. (2026). An Open, Vectorized Closed-Form Solver for the 3D
    Curve-Hold-Curve Point-to-Target Problem. Zenodo. DOI 10.5281/zenodo.21130978.

----------------------------------------------------------------------------
Dedicated to the memory of **Steven J. Sawaryn**, in honour of his decades of
contributions to directional drilling and wellbore-positioning science — this
implements his last and most general solution to a problem he advanced for over
four decades.
----------------------------------------------------------------------------
"""

import numpy as np
from scipy.optimize import minimize_scalar

from ._eq15_c0_quartic import eq15_c0_quartic as _eq15_c0_quartic
from ._landing_c0_poly import landing_c0_poly as _landing_c0_poly


def tangent(inc_deg, azi_deg):
    """Unit tangent [N, E, V] from inclination + azimuth (degrees)."""
    inc, azi = np.radians(inc_deg), np.radians(azi_deg)
    return np.array([np.sin(inc) * np.cos(azi),
                     np.sin(inc) * np.sin(azi),
                     np.cos(inc)])


def _scalars(p1, t1, p4, t4):
    """Dot-product invariants (Eqs. 2-6) from the two stations.

    All five are rotation- and translation-invariant, so the solution is
    frame-free by construction — no canonical-frame transform is required.
    """
    dp = np.asarray(p4, float) - np.asarray(p1, float)
    mu = float(np.asarray(t1, float) @ np.asarray(t4, float))   # mu = t1 . t4
    psi2 = float(dp @ dp)                                        # Eq. 3
    eta1 = float(dp @ t1)                                        # Eq. 4
    eta4 = float(dp @ t4)                                        # Eq. 5
    eta14 = float(dp @ np.cross(t1, t4)) / np.sqrt(1.0 - mu**2)  # Eq. 6
    return psi2, eta1, eta4, eta14, mu


def subtended_angles(beta, psi2, eta1, eta4, eta14, mu, R1, R2):
    """Candidate subtended arc angles (alpha1, alpha2), radians, for a ``beta``.

    Eqs. 18-25: each half-angle tangent ``T = tan(alpha/2)`` solves a quadratic
    ``A T^2 + B T + C = 0``. Returns the two branches per arc; forward-
    verification selects the physical one.
    """
    psb = psi2 - beta**2
    A1 = 4*R1**2*((eta1 + beta)**2 - R2**2*(1 - mu**2))          # Eq. 18
    B1 = 4*R1*(2*R2**2*(eta1 - mu*eta4) - psb*(eta1 + beta))     # Eq. 19
    C1 = psb**2 - 4*R2**2*(psi2 - eta4**2)                       # Eq. 20
    A2 = 4*R2**2*((eta4 + beta)**2 - R1**2*(1 - mu**2))          # Eq. 22
    B2 = 4*R2*(2*R1**2*(eta4 - mu*eta1) - psb*(eta4 + beta))     # Eq. 23
    C2 = psb**2 - 4*R1**2*(psi2 - eta1**2)                       # Eq. 24

    def _roots(A, B, C):
        disc = B*B - 4*A*C
        if A == 0:                # one root finite, the other a half turn
            return [2*np.arctan(-C / B), np.pi] if B != 0 else []
        # A TANGENCY (double root) is a real solution, not an infeasibility --
        # and it is exactly the alpha2 = 0 single-arc boundary a planner lands
        # on whenever it restates a pose-to-point result as a pose constraint.
        # There the discriminant's true value is 0 and it is formed as a
        # difference of two ~4e24 quantities: measured -5.4e08, i.e. -1.2e-16
        # RELATIVE, pure rounding. An absolute ``disc < 0`` test reads that as
        # infeasible and drops BOTH roots, so the whole single-arc solution
        # disappears and the solver returns a multi-km corkscrew instead.
        # Reject only a discriminant negative relative to the terms it was
        # formed from; a genuine infeasibility is O(1) relative.
        if disc < 0:
            if disc < -1e-12 * max(abs(B*B), abs(4*A*C)):
                return []
            disc = 0.0
        sq = np.sqrt(disc)
        return [2*np.arctan2((-B + sq), 2*A),     # Eqs. 21 / 25
                2*np.arctan2((-B - sq), 2*A)]

    return _roots(A1, B1, C1), _roots(A2, B2, C2)


# A turn within this of a full loop is the co-terminal image of a zero turn.
# 1e-5 rad is 0.00057 deg -- 2.5 cm of arc at R = 2500 m, i.e. below any
# meaningful turn -- while a genuine near-full arc (359.99 deg) sits 1.7e-4 rad
# away and is untouched. Sized to swallow the root error at beta -> 0, where the
# zero turn came back as 2*pi - 3.1e-08 rather than machine-zero.
_TURN_SNAP = 1e-5


def _wrap_turn(x):
    """Co-terminal arc angle -> the TRUE turn in [0, 2pi).

    ``subtended_angles`` solves for ``tan(alpha/2)``, so 0 and 2pi are the same
    root and Eqs 11-12 cannot tell them apart: both satisfy the closure
    equations identically. The physical answer is the shorter one, so the
    smallest non-negative representative is taken.

    Plain ``x % (2*pi)`` gets that right everywhere EXCEPT at the zero-arc
    boundary, where a numerically-zero turn comes out slightly NEGATIVE
    (-1.2e-13 rad measured) and wraps to 2pi -- adding a phantom full loop,
    e.g. a 822 m single-arc-plus-hold reported as 7094 m. Snap that back.
    """
    x = np.mod(x, 2 * np.pi)
    return np.where(2 * np.pi - x < _TURN_SNAP, 0.0, x)


# Below this the Gram determinant is exact coplanarity, not an infeasibility.
# The Heron product form is accurate to 6.2e-16 relative, so a genuinely
# unrealisable triple lands orders of magnitude below -1e-12. ONE tolerance,
# used by every site that gates on the determinant -- `forward`,
# `_clc_solutions` and `solve_clc_2d` disagreeing on it is what let a planar
# pose solve on one path and be refused on another.
_GRAM_TOL = 1e-12
_NEAR_HALF_TURN = np.radians(1.0)   # solve_clc: arc within this of pi -> possibly_incomplete


def _gram_det(mu, alpha1, alpha2):
    """Gram determinant of (t1, t_hold, t4) from their pairwise cosines.

    ``1 - mu**2 - c1**2 - c2**2 + 2*mu*c1*c2`` is the determinant of the Gram
    matrix of three unit vectors with pairwise cosines (mu, c1, c2). It is >= 0
    for any realisable configuration and 0 exactly when the three are coplanar --
    so a negative value means either rounding noise or a genuinely unrealisable
    angle triple, and the naive form CANNOT distinguish them: at a near-planar
    solution it carries 8.6e-08 relative error, ample to flip the sign of a
    quantity whose true value is -2.5e-09.

    Evaluated instead by the spherical Heron identity, with sides
    ``a = arccos(mu)``, ``b = alpha1``, ``c = alpha2`` and ``s = (a+b+c)/2``:

        det G = 4 sin(s) sin(s-a) sin(s-b) sin(s-c)

    A PRODUCT of sines rather than a difference of near-equal squares, so the
    small-angle regime stays accurate -- measured 6.2e-16 relative against
    60-digit arithmetic on the same case. A negative result is then trustworthy:
    it means the spherical triangle inequality is violated and NO hold direction
    exists for that angle pair.
    """
    # The determinant depends only on the COSINES, so map every side to its
    # principal value in [0, pi] before applying Heron -- a spherical triangle
    # side of 359 deg is not a side, and feeding a long-way arc in directly
    # makes the identity report a spurious negative.
    a = np.arccos(np.clip(mu, -1.0, 1.0))
    b = np.arccos(np.clip(np.cos(np.asarray(alpha1, float)), -1.0, 1.0))
    c = np.arccos(np.clip(np.cos(np.asarray(alpha2, float)), -1.0, 1.0))
    sp = 0.5 * (a + b + c)
    return 4.0 * np.sin(sp) * np.sin(sp - a) * np.sin(sp - b) * np.sin(sp - c)


def forward(alpha1, alpha2, beta, mu, R1, R2):
    """Forward model (Eqs. 11-13): (eta1, eta4, eta14) from the path parameters.

    Verified exact against SPE-204111-PA Example 2. Returns ``None`` where the
    angular surd is negative (geometrically inconsistent).
    """
    c1, s1 = np.cos(alpha1), np.sin(alpha1)
    c2, s2 = np.cos(alpha2), np.sin(alpha2)
    T1, T2 = np.tan(alpha1/2), np.tan(alpha2/2)
    eta1 = R1*s1 + beta*c1 + R2*T2*(mu + c1)                     # Eq. 11
    eta4 = R1*T1*(mu + c2) + beta*c2 + R2*s2                     # Eq. 12
    # Accurate Gram determinant (see _gram_det): the naive difference-of-squares
    # form cannot tell rounding noise from a genuinely unrealisable angle triple.
    # Exact coplanarity sits AT zero and comes back either side of it, so the
    # test must match the one in _clc_solutions -- an absolute `surd < 0` here
    # rejected all four branches of a planar pose at -5.5e-14 and lost a genuine
    # max_radius (reported on a planar pose, |eta14|/L = 8.8e-17).
    # Gate the DETERMINANT, not the quotient: 1/(1-mu^2) is an amplifier that
    # diverges as the tangents become (anti)parallel, and it turns a -4.5e-17
    # determinant into a -2.4e-12 surd. The determinant is the well-scaled
    # quantity -- bounded by 1, accurate to 6.2e-16 -- so the tolerance belongs
    # on it.
    det = float(_gram_det(mu, alpha1, alpha2))
    if det < -_GRAM_TOL:
        return None
    surd = max(det, 0.0) / (1 - mu**2)
    eta14 = (R1*T1 + beta + R2*T2) * np.sqrt(surd)               # Eq. 13
    return np.array([eta1, eta4, eta14])


def solve_clc_analytical(p1, t1, p4, t4, R1, R2=None, n_scan=4000, tol=1e-6):
    """Solve the CLC point-to-target problem (Sawaryn 2021), forward-verified.

    Parameters
    ----------
    p1, t1 : (3,) array — kickoff position and unit tangent (N, E, V); ``t1`` is
        a unit vector, as tangents are throughout welleng (cf. ``Survey.vec_nev``).
    p4, t4 : (3,) array — target position and unit tangent.
    R1, R2 : float — first/second arc radii (``R2`` defaults to ``R1``, symmetric
        arcs). Unit-agnostic: any length unit, so long as positions and radii
        share it (e.g. all metres, or all feet). The returned lengths come back
        in that same unit; angles are radians.

    Returns
    -------
    list of dict, sorted by total measured depth, each with keys (driller's
    terms in brackets):
    ``beta`` / ``line`` — straight tangent length (the hold section);
    ``alpha1``, ``alpha2`` — subtended arc angles in radians (the dogleg of each
    build/turn); ``arc1``, ``arc2`` — arc lengths ``R*alpha`` (the build
    sections); ``total_md`` — total measured depth; ``residual``. The build-plane
    toolface is not returned but is recoverable from the reconstructed tangent.
    Complete: every real CLC solution is returned.
    """
    if R2 is None:
        R2 = R1
    psi2, eta1, eta4, eta14, mu = _scalars(p1, t1, p4, t4)
    target = np.array([eta1, eta4, eta14])

    def best_branch(beta):
        a1s, a2s = subtended_angles(beta, psi2, eta1, eta4, eta14, mu, R1, R2)
        best = (np.inf, None, None)
        for a1 in a1s:
            for a2 in a2s:
                f = forward(a1, a2, beta, mu, R1, R2)
                if f is not None:
                    # Eq. 13 carries a ± out-of-plane branch: match |eta14|
                    # (sign is resolved at path reconstruction).
                    r = float(np.sqrt((f[0] - target[0])**2
                                      + (f[1] - target[1])**2
                                      + (abs(f[2]) - abs(target[2]))**2))
                    if r < best[0]:
                        best = (r, a1, a2)
        return best

    def residual(beta):
        return best_branch(beta)[0]

    b_max = 5.0 * np.sqrt(psi2)
    grid = np.linspace(1e-4 * np.sqrt(psi2), b_max, n_scan)  # grid-lint: ok seeds, minimize_scalar polishes
    res = np.array([residual(b) for b in grid])

    solutions = []
    for i in range(1, len(grid) - 1):
        if res[i] < res[i-1] and res[i] < res[i+1] and res[i] < 0.1 * np.sqrt(psi2):
            opt = minimize_scalar(
                residual, bracket=(grid[i-1], grid[i], grid[i+1]))
            beta = float(opt.x)
            r, a1, a2 = best_branch(beta)
            if r > tol * np.sqrt(psi2):
                continue
            arc1, arc2 = R1 * abs(a1), R2 * abs(a2)
            sol = dict(beta=beta, alpha1=a1, alpha2=a2,
                       arc1=arc1, line=beta, arc2=arc2,
                       total_md=arc1 + beta + arc2, residual=r)
            if not any(abs(s['beta'] - beta) < 1e-3 for s in solutions):
                solutions.append(sol)

    solutions.sort(key=lambda s: s['total_md'])
    return solutions


def eq15(beta, psi2, eta1, eta4, eta14, mu, R1, R2):
    """Sawaryn (2021) Eq. 15 as printed: a degree-10 polynomial in ``beta``,
    zero at the hold of every path.

    :func:`solve_clc` uses its coefficients in ``beta``, ``_eq15_coeffs``.
    """
    b2, mu2 = beta * beta, mu * mu
    A = (eta1 + eta4 + (1 + mu) * beta)**2 + (1 - mu2) * eta14**2
    inner1 = ((psi2 - b2)**2 - 4*R1**2*(psi2 - eta1**2)
              - 4*R2**2*(psi2 - eta4**2) + 4*R1**2*R2**2*(1 - mu)**2)**2
    inner2 = 16*R1**2*R2**2*(((1 + mu)*psi2 - 2*eta1*eta4 - (1 - mu)*b2)**2
                             + 4*b2*(1 - mu2)*eta14**2)
    inner3 = ((psi2 - b2)**2 + 4*(R1**2*eta1**2 + R2**2*eta4**2)
              + 4*R1**2*R2**2*(1 - mu)**2
              + 4*(R1**2 - R2**2)*(eta1 - eta4)*beta
              - 2*(R1**2 + R2**2)*((1 - mu)*(psi2 - b2) + 2*eta1*eta4))
    return (A*(inner1 - inner2)
            + 32*R1**2*R2**2*(1 + mu)*(1 - mu2)*eta14**2*inner3)


def solve_clc_resultant(p1, t1, p4, t4, R1, R2=None):
    """Complete CLC solve via per-instance resultant elimination.

    Independent cross-check for the vectorised ``solve_clc`` (exercised in the
    test suite); not on welleng's hot path.

    Eliminates the two half-angle tangents from Sawaryn's clean forward
    equations (11-13) by exact-rational resultants -> a polynomial in beta whose
    real positive roots include EVERY CLC solution (complete *by construction* -
    unlike the scan-based ``solve_clc_analytical``, which can drop large-angle /
    min-MD roots). Spurious roots (from clearing the half-angle denominators and
    squaring Eq. 13) are removed by forward-verification.

    Fast (~90ms/solve; python-flint resultant + arbitrary-precision acb roots,
    scale-normalised so coefficients stay representable) and complete +
    deterministic. The rational inputs are truncated to ~5 digits (1e5): the
    forward-verification filter rejects any root that drifts, so the lower
    precision buys ~2.4x speed with no loss of completeness.
    """
    if R2 is None:
        R2 = R1
    import flint
    from fractions import Fraction
    if not hasattr(flint, 'fmpq_mpoly_ctx'):        # some python-flint builds omit it
        raise ImportError(
            "solve_clc_resultant needs python-flint with rational multivariate "
            "polynomials (flint.fmpq_mpoly_ctx); this build lacks it. It is only an "
            "independent cross-check — use solve_clc to solve.")
    flint.ctx.prec = 400
    psi2, eta1, eta4, eta14, mu = _scalars(p1, t1, p4, t4)
    L = np.sqrt(psi2)                              # characteristic length -> O(1) coeffs

    def fq(x):
        f = Fraction(float(x)).limit_denominator(10**5)
        return flint.fmpq(f.numerator, f.denominator)

    ctx = flint.fmpq_mpoly_ctx.get(['T1', 'T2', 'B'], flint.Ordering.lex)
    T1, T2, B = ctx.gens()
    e1, e4, e14, m, r1, r2 = (fq(eta1/L), fq(eta4/L), fq(eta14/L),
                              fq(mu), fq(R1/L), fq(R2/L))
    # Sawaryn's clean forward eqs 11,12,13^2 with the half-angle denominators cleared
    P1 = r1*2*T1 + B*(1 - T1**2) + r2*T2*(m*(1 + T1**2) + (1 - T1**2)) - e1*(1 + T1**2)
    P2 = r1*T1*(m*(1 + T2**2) + (1 - T2**2)) + B*(1 - T2**2) + r2*2*T2 - e4*(1 + T2**2)
    u1p, u1m, u2p, u2m = 1 + T1**2, 1 - T1**2, 1 + T2**2, 1 - T2**2
    surd = ((1 - m**2)*u1p**2*u2p**2 - u1m**2*u2p**2 - u1p**2*u2m**2
            + 2*m*u1m*u2m*u1p*u2p)
    P3 = (r1*T1 + B + r2*T2)**2 * surd - e14**2*(1 - m**2)*u1p**2*u2p**2
    # eliminate T1 (index 0), then T2 (index 1) -> univariate polynomial in B
    F = P1.resultant(P2, 0).resultant(P1.resultant(P3, 0), 1)
    deg = max(mn[2] for mn in F.monoms())
    cl = [flint.fmpq(0)]*(deg + 1)
    for mn, co in zip(F.monoms(), F.coeffs()):
        cl[mn[2]] = co
    Fp = flint.fmpq_poly(cl)
    sqf = Fp // Fp.gcd(Fp.derivative())            # squarefree part (acb roots need it)
    roots = flint.acb_poly([sqf[i] for i in range(sqf.degree() + 1)]).roots()
    betas = sorted({float(z.real)*L for z in roots
                    if abs(float(z.imag)) < 1e-5 and float(z.real) > 1e-6})
    # The 1e5-truncated polynomial localises each root to ~1e-2; polish it
    # against the EXACT invariants so the path hits the target to ~1e-12 while
    # the resultant stays cheap. Spurious roots never reach zero -> filtered.
    from scipy.optimize import minimize_scalar

    def _resid(b):
        a1s, a2s = subtended_angles(b, psi2, eta1, eta4, eta14, mu, R1, R2)
        best = np.inf
        for a1 in a1s:
            for a2 in a2s:
                f = forward(a1, a2, b, mu, R1, R2)
                if f is not None:
                    best = min(best, np.sqrt((f[0]-eta1)**2 + (f[1]-eta4)**2
                                             + (abs(f[2])-abs(eta14))**2))
        return best

    tol = 1e-4 * np.sqrt(psi2)                     # acceptance (loose; spurious are far)
    xatol = 1e-9 * max(L, 1.0)                      # scale-relative polish precision
    sols = []
    for i, b0 in enumerate(betas):
        lo = betas[i-1] if i else 0.0
        hi = betas[i+1] if i + 1 < len(betas) else b0 + 0.02*L
        w = min(0.02*L, 0.4*(b0 - lo), 0.4*(hi - b0))
        b = float(minimize_scalar(_resid, bounds=(max(1e-9, b0 - w), b0 + w),
                                  method='bounded', options={'xatol': xatol}).x)
        if _resid(b) >= tol or any(abs(b - s['beta']) < 1e-3 for s in sols):
            continue
        a1s, a2s = subtended_angles(b, psi2, eta1, eta4, eta14, mu, R1, R2)
        for a1 in a1s:
            for a2 in a2s:
                f = forward(a1, a2, b, mu, R1, R2)
                if f is None:
                    continue
                res = np.sqrt((f[0]-eta1)**2 + (f[1]-eta4)**2 + (abs(f[2])-abs(eta14))**2)
                if res < tol:
                    arc1, arc2 = R1*abs(a1), R2*abs(a2)
                    sols.append(dict(beta=b, alpha1=a1, alpha2=a2,
                                     arc1=arc1, line=b, arc2=arc2,
                                     total_md=arc1 + b + arc2, residual=res))
                    break
            else:
                continue
            break
    sols.sort(key=lambda s: s['total_md'])
    return sols


# ----------------------------------------------------------------------------
# Closed-form solver -- Sawaryn (2021) Eq. 15.
# ----------------------------------------------------------------------------
def _eq15_coeff(k, psi2, g1, g4, l, R1, R2):
    """ONE coefficient ``c<k>`` of Eq. 15 (see :func:`_eq15_coeffs`).

    A caller that needs a single coefficient should not pay for the other ten.
    The critical-radius solve needs only ``c0``, and evaluating all eleven cost
    it 2.5x -- measured at 33.3 vs 14.0 ms for N = 10,000 and
    1004.6 vs 386.5 ms for N = 200,000. They had worked around it by extracting
    ``c0`` into generated modules of their own, which had to be regenerated on
    every pin bump; this removes that seam.

    The expressions are the machine-generated ones from ``_eq15_coeffs``, moved
    mechanically and verified BIT-IDENTICAL over random invariants -- these are
    ~4000-term expansions no human edits by hand, so the move was scripted and
    checked rather than typed.
    """
    if k == 0:
        return 2*g1*g4*psi2**4+psi2**5-l*psi2**5+16*g1**3*g4*psi2**2*R1**2+8*g1**2*psi2**3*R1**2-16*g1*g4*psi2**3*R1**2-8*g1**2*l*psi2**3*R1**2-8*psi2**4*R1**2+8*l*psi2**4*R1**2+32*g1**5*g4*R1**4+16*g1**4*psi2*R1**4-64*g1**3*g4*psi2*R1**4-16*g1**4*l*psi2*R1**4-32*g1**2*psi2**2*R1**4+32*g1*g4*psi2**2*R1**4+32*g1**2*l*psi2**2*R1**4+16*psi2**3*R1**4-16*l*psi2**3*R1**4+16*g1*g4**3*psi2**2*R2**2-16*g1*g4*psi2**3*R2**2+8*g4**2*psi2**3*R2**2-8*g4**2*l*psi2**3*R2**2-8*psi2**4*R2**2+8*l*psi2**4*R2**2-64*g1**3*g4**3*R1**2*R2**2-64*g1**3*g4*psi2*R1**2*R2**2+96*g1**2*g4**2*psi2*R1**2*R2**2-64*g1*g4**3*psi2*R1**2*R2**2+160*g1**2*g4**2*l*psi2*R1**2*R2**2-64*g1**2*psi2**2*R1**2*R2**2+112*g1*g4*psi2**2*R1**2*R2**2-64*g4**2*psi2**2*R1**2*R2**2+32*g1**2*l*psi2**2*R1**2*R2**2-32*g1*g4*l*psi2**2*R1**2*R2**2+32*g4**2*l*psi2**2*R1**2*R2**2-80*g1*g4*l**2*psi2**2*R1**2*R2**2+56*psi2**3*R1**2*R2**2-72*l*psi2**3*R1**2*R2**2+8*l**2*psi2**3*R1**2*R2**2+8*l**3*psi2**3*R1**2*R2**2-128*g1**4*R1**4*R2**2+192*g1**3*g4*R1**4*R2**2-128*g1**2*g4**2*R1**4*R2**2+128*g1*g4**3*R1**4*R2**2+128*g1**3*g4*l*R1**4*R2**2-256*g1**2*g4**2*l*R1**4*R2**2+64*g1**3*g4*l**2*R1**4*R2**2+224*g1**2*psi2*R1**4*R2**2-192*g1*g4*psi2*R1**4*R2**2+64*g4**2*psi2*R1**4*R2**2-160*g1**2*l*psi2*R1**4*R2**2-64*g4**2*l*psi2*R1**4*R2**2-32*g1**2*l**2*psi2*R1**4*R2**2+192*g1*g4*l**2*psi2*R1**4*R2**2-32*g1**2*l**3*psi2*R1**4*R2**2-96*psi2**2*R1**4*R2**2+160*l*psi2**2*R1**4*R2**2-32*l**2*psi2**2*R1**4*R2**2-32*l**3*psi2**2*R1**4*R2**2+32*g1*g4**5*R2**4-64*g1*g4**3*psi2*R2**4+16*g4**4*psi2*R2**4-16*g4**4*l*psi2*R2**4+32*g1*g4*psi2**2*R2**4-32*g4**2*psi2**2*R2**4+32*g4**2*l*psi2**2*R2**4+16*psi2**3*R2**4-16*l*psi2**3*R2**4+128*g1**3*g4*R1**2*R2**4-128*g1**2*g4**2*R1**2*R2**4+192*g1*g4**3*R1**2*R2**4-128*g4**4*R1**2*R2**4-256*g1**2*g4**2*l*R1**2*R2**4+128*g1*g4**3*l*R1**2*R2**4+64*g1*g4**3*l**2*R1**2*R2**4+64*g1**2*psi2*R1**2*R2**4-192*g1*g4*psi2*R1**2*R2**4+224*g4**2*psi2*R1**2*R2**4-64*g1**2*l*psi2*R1**2*R2**4-160*g4**2*l*psi2*R1**2*R2**4+192*g1*g4*l**2*psi2*R1**2*R2**4-32*g4**2*l**2*psi2*R1**2*R2**4-32*g4**2*l**3*psi2*R1**2*R2**4-96*psi2**2*R1**2*R2**4+160*l*psi2**2*R1**2*R2**4-32*l**2*psi2**2*R1**2*R2**4-32*l**3*psi2**2*R1**2*R2**4-128*g1**2*R1**4*R2**4+32*g1*g4*R1**4*R2**4-128*g4**2*R1**4*R2**4+256*g1**2*l*R1**4*R2**4+128*g1*g4*l*R1**4*R2**4+256*g4**2*l*R1**4*R2**4-128*g1**2*l**2*R1**4*R2**4-320*g1*g4*l**2*R1**4*R2**4-128*g4**2*l**2*R1**4*R2**4+128*g1*g4*l**3*R1**4*R2**4+32*g1*g4*l**4*R1**4*R2**4+144*psi2*R1**4*R2**4-336*l*psi2*R1**4*R2**4+160*l**2*psi2*R1**4*R2**4+96*l**3*psi2*R1**4*R2**4-48*l**4*psi2*R1**4*R2**4-16*l**5*psi2*R1**4*R2**4
    elif k == 1:
        return 2*g1*psi2**4+2*g4*psi2**4+16*g1**3*psi2**2*R1**2+16*g1**2*g4*psi2**2*R1**2-16*g1*psi2**3*R1**2-16*g4*psi2**3*R1**2+32*g1**5*R1**4+32*g1**4*g4*R1**4-64*g1**3*psi2*R1**4-64*g1**2*g4*psi2*R1**4+32*g1*psi2**2*R1**4+32*g4*psi2**2*R1**4+16*g1*g4**2*psi2**2*R2**2+16*g4**3*psi2**2*R2**2-16*g1*psi2**3*R2**2-16*g4*psi2**3*R2**2-64*g1**3*g4**2*R1**2*R2**2-64*g1**2*g4**3*R1**2*R2**2-64*g1**3*psi2*R1**2*R2**2+64*g1**2*g4*psi2*R1**2*R2**2+64*g1*g4**2*psi2*R1**2*R2**2-64*g4**3*psi2*R1**2*R2**2+128*g1**2*g4*l*psi2*R1**2*R2**2+128*g1*g4**2*l*psi2*R1**2*R2**2+48*g1*psi2**2*R1**2*R2**2+48*g4*psi2**2*R1**2*R2**2-96*g1*l*psi2**2*R1**2*R2**2-96*g4*l*psi2**2*R1**2*R2**2-16*g1*l**2*psi2**2*R1**2*R2**2-16*g4*l**2*psi2**2*R1**2*R2**2-64*g1**3*R1**4*R2**2+192*g1**2*g4*R1**4*R2**2-128*g1*g4**2*R1**4*R2**2+128*g4**3*R1**4*R2**2-128*g1**3*l*R1**4*R2**2+128*g1**2*g4*l*R1**4*R2**2-256*g1*g4**2*l*R1**4*R2**2+64*g1**3*l**2*R1**4*R2**2+64*g1**2*g4*l**2*R1**4*R2**2+64*g1*psi2*R1**4*R2**2-192*g4*psi2*R1**4*R2**2+128*g1*l*psi2*R1**4*R2**2+128*g4*l*psi2*R1**4*R2**2-192*g1*l**2*psi2*R1**4*R2**2+64*g4*l**2*psi2*R1**4*R2**2+32*g1*g4**4*R2**4+32*g4**5*R2**4-64*g1*g4**2*psi2*R2**4-64*g4**3*psi2*R2**4+32*g1*psi2**2*R2**4+32*g4*psi2**2*R2**4+128*g1**3*R1**2*R2**4-128*g1**2*g4*R1**2*R2**4+192*g1*g4**2*R1**2*R2**4-64*g4**3*R1**2*R2**4-256*g1**2*g4*l*R1**2*R2**4+128*g1*g4**2*l*R1**2*R2**4-128*g4**3*l*R1**2*R2**4+64*g1*g4**2*l**2*R1**2*R2**4+64*g4**3*l**2*R1**2*R2**4-192*g1*psi2*R1**2*R2**4+64*g4*psi2*R1**2*R2**4+128*g1*l*psi2*R1**2*R2**4+128*g4*l*psi2*R1**2*R2**4+64*g1*l**2*psi2*R1**2*R2**4-192*g4*l**2*psi2*R1**2*R2**4+32*g1*R1**4*R2**4+32*g4*R1**4*R2**4-128*g1*l*R1**4*R2**4-128*g4*l*R1**4*R2**4+192*g1*l**2*R1**4*R2**4+192*g4*l**2*R1**4*R2**4-128*g1*l**3*R1**4*R2**4-128*g4*l**3*R1**4*R2**4+32*g1*l**4*R1**4*R2**4+32*g4*l**4*R1**4*R2**4
    elif k == 2:
        return -8*g1*g4*psi2**3-3*psi2**4+5*l*psi2**4-32*g1**3*g4*psi2*R1**2-8*g1**2*psi2**2*R1**2+32*g1*g4*psi2**2*R1**2+24*g1**2*l*psi2**2*R1**2+8*psi2**3*R1**2-24*l*psi2**3*R1**2+16*g1**4*R1**4+16*g1**4*l*R1**4-32*g1**2*psi2*R1**4-32*g1**2*l*psi2*R1**4+16*psi2**2*R1**4+16*l*psi2**2*R1**4-32*g1*g4**3*psi2*R2**2+32*g1*g4*psi2**2*R2**2-8*g4**2*psi2**2*R2**2+24*g4**2*l*psi2**2*R2**2+8*psi2**3*R2**2-24*l*psi2**3*R2**2+128*g1**3*g4*R1**2*R2**2-160*g1**2*g4**2*R1**2*R2**2+128*g1*g4**3*R1**2*R2**2-160*g1**2*g4**2*l*R1**2*R2**2+96*g1**2*psi2*R1**2*R2**2-96*g1*g4*psi2*R1**2*R2**2+96*g4**2*psi2*R1**2*R2**2-96*g1**2*l*psi2*R1**2*R2**2+64*g1*g4*l*psi2*R1**2*R2**2-96*g4**2*l*psi2*R1**2*R2**2+160*g1*g4*l**2*psi2*R1**2*R2**2-88*psi2**2*R1**2*R2**2+56*l*psi2**2*R1**2*R2**2-8*l**2*psi2**2*R1**2*R2**2-24*l**3*psi2**2*R1**2*R2**2-32*g1**2*R1**4*R2**2-64*g4**2*R1**4*R2**2+32*g1**2*l*R1**4*R2**2+128*g1*g4*l*R1**4*R2**2+64*g4**2*l*R1**4*R2**2-32*g1**2*l**2*R1**4*R2**2-128*g1*g4*l**2*R1**4*R2**2+32*g1**2*l**3*R1**4*R2**2+32*psi2*R1**4*R2**2-32*l*psi2*R1**4*R2**2-32*l**2*psi2*R1**4*R2**2+32*l**3*psi2*R1**4*R2**2+16*g4**4*R2**4+16*g4**4*l*R2**4-32*g4**2*psi2*R2**4-32*g4**2*l*psi2*R2**4+16*psi2**2*R2**4+16*l*psi2**2*R2**4-64*g1**2*R1**2*R2**4-32*g4**2*R1**2*R2**4+64*g1**2*l*R1**2*R2**4+128*g1*g4*l*R1**2*R2**4+32*g4**2*l*R1**2*R2**4-128*g1*g4*l**2*R1**2*R2**4-32*g4**2*l**2*R1**2*R2**4+32*g4**2*l**3*R1**2*R2**4+32*psi2*R1**2*R2**4-32*l*psi2*R1**2*R2**4-32*l**2*psi2*R1**2*R2**4+32*l**3*psi2*R1**2*R2**4+16*R1**4*R2**4-48*l*R1**4*R2**4+32*l**2*R1**4*R2**4+32*l**3*R1**4*R2**4-48*l**4*R1**4*R2**4+16*l**5*R1**4*R2**4
    elif k == 3:
        return -8*g1*psi2**3-8*g4*psi2**3-32*g1**3*psi2*R1**2-32*g1**2*g4*psi2*R1**2+32*g1*psi2**2*R1**2+32*g4*psi2**2*R1**2-32*g1*g4**2*psi2*R2**2-32*g4**3*psi2*R2**2+32*g1*psi2**2*R2**2+32*g4*psi2**2*R2**2+128*g1**3*R1**2*R2**2+128*g4**3*R1**2*R2**2-128*g1**2*g4*l*R1**2*R2**2-128*g1*g4**2*l*R1**2*R2**2-96*g1*psi2*R1**2*R2**2-96*g4*psi2*R1**2*R2**2+64*g1*l*psi2*R1**2*R2**2+64*g4*l*psi2*R1**2*R2**2+32*g1*l**2*psi2*R1**2*R2**2+32*g4*l**2*psi2*R1**2*R2**2
    elif k == 4:
        return 12*g1*g4*psi2**2+2*psi2**3-10*l*psi2**3+16*g1**3*g4*R1**2-8*g1**2*psi2*R1**2-16*g1*g4*psi2*R1**2-24*g1**2*l*psi2*R1**2+8*psi2**2*R1**2+24*l*psi2**2*R1**2+16*g1*g4**3*R2**2-16*g1*g4*psi2*R2**2-8*g4**2*psi2*R2**2-24*g4**2*l*psi2*R2**2+8*psi2**2*R2**2+24*l*psi2**2*R2**2+32*g1**2*R1**2*R2**2-80*g1*g4*R1**2*R2**2+32*g4**2*R1**2*R2**2+64*g1**2*l*R1**2*R2**2-32*g1*g4*l*R1**2*R2**2+64*g4**2*l*R1**2*R2**2-80*g1*g4*l**2*R1**2*R2**2-24*psi2*R1**2*R2**2+8*l*psi2*R1**2*R2**2-8*l**2*psi2*R1**2*R2**2+24*l**3*psi2*R1**2*R2**2
    elif k == 5:
        return 12*g1*psi2**2+12*g4*psi2**2+16*g1**3*R1**2+16*g1**2*g4*R1**2-16*g1*psi2*R1**2-16*g4*psi2*R1**2+16*g1*g4**2*R2**2+16*g4**3*R2**2-16*g1*psi2*R2**2-16*g4*psi2*R2**2-16*g1*R1**2*R2**2-16*g4*R1**2*R2**2+32*g1*l*R1**2*R2**2+32*g4*l*R1**2*R2**2-16*g1*l**2*R1**2*R2**2-16*g4*l**2*R1**2*R2**2
    elif k == 6:
        return -8*g1*g4*psi2+2*psi2**2+10*l*psi2**2+8*g1**2*R1**2+8*g1**2*l*R1**2-8*psi2*R1**2-8*l*psi2*R1**2+8*g4**2*R2**2+8*g4**2*l*R2**2-8*psi2*R2**2-8*l*psi2*R2**2-8*R1**2*R2**2+8*l*R1**2*R2**2+8*l**2*R1**2*R2**2-8*l**3*R1**2*R2**2
    elif k == 7:
        return -8*g1*psi2-8*g4*psi2
    elif k == 8:
        return 2*g1*g4-3*psi2-5*l*psi2
    elif k == 9:
        return 2*g1+2*g4
    elif k == 10:
        return 1+l
    raise IndexError(f"Eq. 15 has coefficients c0..c10, not c{k}")


def _eq15_coeffs(psi2, g1, g4, l, R1, R2):
    """Sawaryn (2021) Eq. 15 -- the degree-10 closed-form polynomial in
    beta. Coefficients c0..c10 as functions of the frame-invariants
    g1=eta1=Dp.t1, g4=eta4=Dp.t4, l=mu=t1.t4, psi2=|Dp|^2, and the arc radii R1,R2
    (eta14 is folded into psi2 via psi2 = (g1^2+g4^2-2 l g1 g4)/(1-l^2) + eta14^2).
    Derived by computer-algebra surd-elimination of the half-angle tangents
    (Appendix B, Eqs. B-15, B-16, B-19, via resultant elimination); equal to
    the printed equation (:func:`eq15`) up to one common factor. Reproducible in
    any CAS.
    Evaluate with scale-normalised invariants (psi2=1, g/L, R/L) for conditioning;
    roots are beta/L."""
    return [_eq15_coeff(k, psi2, g1, g4, l, R1, R2) for k in range(11)]

def _companion_roots(co):
    """Roots of a batch of degree-10 polynomials via companion-matrix eigenvalues.

    ``co``: (11, N) array, rows ``c0..c10`` (``c10`` the leading coeff). Returns
    (N, 10) complex roots. This is what makes the closed form *vectorisable* -
    one ``np.linalg.eigvals`` call over all N pairs, no Python loop.
    """
    N = co.shape[1]
    C = np.zeros((N, 10, 10))
    C[:, 1:, :-1] = np.eye(9)[None]
    C[:, :, -1] = -(co[:10] / co[10]).T
    return np.linalg.eigvals(C)


def _clc_recon(b, a1, a2, R1, R2, e1, e4, e14, M):
    """The three CLC closure residuals at (beta, alpha1, alpha2).

    These are the ORIGINAL equations the closed form is derived from -- the
    degree-10 polynomial (Eq. 15) is an ELIMINATED form of them. Returned
    stacked on the last axis so a refinement step can drive them to zero.
    """
    c1, s1 = np.cos(a1), np.sin(a1)
    c2, s2 = np.cos(a2), np.sin(a2)
    t1h, t2h = np.tan(a1 / 2), np.tan(a2 / 2)
    f1 = R1 * s1 + b * c1 + R2 * t2h * (M + c1)
    f4 = R1 * t1h * (M + c2) + b * c2 + R2 * s2
    with np.errstate(divide="ignore", invalid="ignore"):
        sd = (1 - M ** 2 - c1 ** 2 - c2 ** 2 + 2 * M * c1 * c2) / (1 - M ** 2)
    f14 = (R1 * t1h + b + R2 * t2h) * np.sqrt(np.maximum(sd, 0.0))
    return np.stack([f1 - e1, f4 - e4, np.abs(f14) - np.abs(e14)], axis=-1)


def _clc_refine(b, a1, a2, R1, R2, e1, e4, e14, M, mask, iters=12):
    """Gauss-Newton the closure residuals to machine precision, in place.

    WHY THIS EXISTS. The closed form is exact, but this evaluation path is not:
    Eq. 15 is reached by ELIMINATION, and its companion-matrix roots are
    ill-conditioned once R >> L. Measured on a 100 m throw with a 0.5 deg
    tangent change: beta satisfies the polynomial to 1e-14 at EVERY radius,
    yet the closure residual grows 3e-4 (R=286) -> 2.2e-3 (573) -> 2.2e-1
    (1719) -> 5.0e-1 (2292), because a polynomial-residual of 1e-14 maps to a
    beta error amplified by ~R. So the root is a good root of the WRONG
    equation. Refining against the original equations restores machine
    precision (5.6e-14) and recovers md 100.00 for a 100 m throw.

    NB polishing beta against the POLYNOMIAL does nothing (measured 1.0x) --
    it is already at 1e-14. The target has to be the closure residuals.

    Only the entries flagged by ``mask`` are refined, so well-conditioned
    solves (the common case) pay nothing.
    """
    if not mask.any():
        return b, a1, a2
    idx = np.nonzero(mask)
    x = np.stack([b[idx], a1[idx], a2[idx]], axis=-1)          # (m, 3)
    R1m, R2m = np.broadcast_to(R1, b.shape)[idx], np.broadcast_to(R2, b.shape)[idx]
    e1m = np.broadcast_to(e1, b.shape)[idx]
    e4m = np.broadcast_to(e4, b.shape)[idx]
    e14m = np.broadcast_to(e14, b.shape)[idx]
    Mm = np.broadcast_to(M, b.shape)[idx]

    def f(v):
        return _clc_recon(v[..., 0], v[..., 1], v[..., 2],
                          R1m, R2m, e1m, e4m, e14m, Mm)

    scale = np.maximum(np.abs(e1m) + np.abs(e4m) + R1m + R2m, 1.0)
    for _ in range(iters):
        r = f(x)
        if not np.isfinite(r).all():
            break
        if (np.linalg.norm(r, axis=-1) < 1e-13 * scale).all():
            break                       # converged -- stop paying for iterations
        J = np.empty(r.shape + (3,))
        for j in range(3):
            h = 1e-7 * np.maximum(np.abs(x[..., j]), 1e-3)
            xp = x.copy(); xp[..., j] += h
            J[..., j] = (f(xp) - r) / h[..., None]
        try:
            dx = np.linalg.solve(J, -r[..., None])[..., 0]
        except np.linalg.LinAlgError:
            dx = np.einsum('...ij,...j->...i', np.linalg.pinv(J), -r)
        step = np.where(np.isfinite(dx), dx, 0.0)
        # A refinement is a PRECISION operation, never a search: cap each step
        # hard so it cannot walk into a neighbouring basin. Without this, an
        # angle near zero can absorb a ~0.5 rad step and land on a co-terminal
        # long-way root, which silently changes WHICH solution is returned and
        # breaks monotonicity in the radius.
        lim = np.stack([
            np.maximum(np.abs(x[..., 0]), 1.0) * 0.05,       # beta: 5%
            np.full(x.shape[:-1], 0.02),                     # alpha1: ~1.1 deg
            np.full(x.shape[:-1], 0.02),                     # alpha2
        ], axis=-1)
        x = x + np.clip(step, -lim, lim)

    # Accept per-entry only when the refinement genuinely IMPROVED the closure
    # residual AND left the solution in its own basin -- same arc branch
    # (direct stays direct, long-way stays long-way) and beta still positive.
    # Anything else keeps the seed, so refinement can only sharpen a solution,
    # never substitute a different one.
    seed = np.stack([b[idx], a1[idx], a2[idx]], axis=-1)
    r_seed = np.linalg.norm(f(seed), axis=-1)
    r_new = np.linalg.norm(f(x), axis=-1)
    same_branch = (
        ((np.abs(x[..., 1]) > np.pi) == (np.abs(seed[..., 1]) > np.pi))
        & ((np.abs(x[..., 2]) > np.pi) == (np.abs(seed[..., 2]) > np.pi))
    )
    keep = (np.isfinite(x).all(-1) & (r_new < r_seed) & same_branch
            & (x[..., 0] > 0))
    b, a1, a2 = b.copy(), a1.copy(), a2.copy()
    for arr, j in ((b, 0), (a1, 1), (a2, 2)):
        vals = arr[idx]
        vals[keep] = x[..., j][keep]
        arr[idx] = vals
    return b, a1, a2


def _clc_solutions(P1, T1, P4, T4, R1, R2):
    """Core engine: every CLC solution per pair (general, non-degenerate case).

    Returns ``(beta, alpha1, alpha2, total_md, valid)``, each (N, 10): the full
    candidate set (roots of Eq. 15) with the forward-verified arc
    angles, measured depth, and a validity mask. Selection (shortest / all) is
    left to the public wrappers. Assumes ``|mu| < 1`` and ``eta14 != 0`` (route
    ``|eta14|~0`` / ``|mu|~1`` to :func:`solve_clc_2d`).
    """
    P1, T1, P4, T4 = (np.asarray(a, float) for a in (P1, T1, P4, T4))
    dp = P4 - P1
    mu = np.einsum('ij,ij->i', T1, T4)
    psi2 = np.einsum('ij,ij->i', dp, dp)
    eta1 = np.einsum('ij,ij->i', dp, T1)
    eta4 = np.einsum('ij,ij->i', dp, T4)
    with np.errstate(divide='ignore', invalid='ignore'):
        eta14 = np.einsum('ij,ij->i', dp, np.cross(T1, T4)) / np.sqrt(1.0 - mu**2)
    L = np.sqrt(psi2)
    N = len(psi2)
    R1a = np.broadcast_to(np.asarray(R1, float), (N,))
    R2a = np.broadcast_to(np.asarray(R2, float), (N,))
    co = np.array(_eq15_coeffs(np.ones(N), eta1/L, eta4/L, mu, R1a/L, R2a/L))
    # Degenerate pairs (|mu|=1) drop the polynomial's order: the leading
    # coefficient vanishes (or coefficients go non-finite), so the companion
    # divide co[:10]/co[10] would blow up. Neutralise those columns so eigvals
    # does not raise, and mark them invalid below. Callers route |mu|=1 to
    # solve_clc_2d, the planar/parallel form (Sawaryn 2021, Eq. 34).
    scale = np.max(np.abs(co), axis=0)
    bad = (~np.isfinite(co).all(axis=0)) | (np.abs(co[10]) < 1e-12 * (scale + 1e-300))
    if bad.any():
        co[:, bad] = 0.0
        co[10, bad] = 1.0                            # dummy monic -> finite roots
    roots = _companion_roots(co) * L[:, None]
    b, bi = roots.real, roots.imag
    # A near-real root must not be discarded on an ABSOLUTE imaginary tolerance.
    # Eq. 15 is ill-conditioned, so two nearby real roots collide into a conjugate
    # pair under tiny coefficient error (textbook Wilkinson). Measured on a
    # 56.8 m throw with 0.64 deg of turn: at DLS 0.79 the roots are 25.82 and
    # 16.71 (giving the trivial 56.8 m connection); at DLS 0.80 they are
    # 23.7737 +/- 5.053i and BOTH were dropped, so the solver silently returned a
    # 13,557 m corkscrew instead. Scattered across radii that reads to a caller as
    # an intermittently-failing solver, and it corrupted every consumer bisection
    # in the family.
    #
    # So admit the REAL PART of a near-real pair (imaginary part small RELATIVE to
    # the root) and let the closure refinement adjudicate -- that is what it is
    # for, and a genuinely spurious candidate still fails the residual test.
    ok = (np.abs(bi) < 0.5 * (np.abs(b) + 1e-9)) & (b > 1e-6)
    R1b, R2b = R1a[:, None], R2a[:, None]
    ps, e1, e4 = psi2[:, None], eta1[:, None], eta4[:, None]
    e14, M, psb = eta14[:, None], mu[:, None], psi2[:, None] - b**2
    A1 = 4*R1b**2*((e1+b)**2 - R2b**2*(1-M**2)); B1 = 4*R1b*(2*R2b**2*(e1-M*e4)-psb*(e1+b)); C1 = psb**2-4*R2b**2*(ps-e4**2)
    A2 = 4*R2b**2*((e4+b)**2 - R1b**2*(1-M**2)); B2 = 4*R2b*(2*R1b**2*(e4-M*e1)-psb*(e4+b)); C2 = psb**2-4*R1b**2*(ps-e1**2)
    d1 = np.maximum(B1**2 - 4*A1*C1, 0.0); d2 = np.maximum(B2**2 - 4*A2*C2, 0.0)
    res4, a1_4, a2_4 = [], [], []
    for s1 in (1, -1):
        a1 = 2*np.arctan2(-B1 + s1*np.sqrt(d1), 2*A1)
        for s2 in (1, -1):
            a2 = 2*np.arctan2(-B2 + s2*np.sqrt(d2), 2*A2)
            c1, sn1 = np.cos(a1), np.sin(a1); c2, sn2 = np.cos(a2), np.sin(a2)
            t1h, t2h = np.tan(a1/2), np.tan(a2/2)
            f1 = R1b*sn1 + b*c1 + R2b*t2h*(M+c1)
            f4 = R1b*t1h*(M+c2) + b*c2 + R2b*sn2
            with np.errstate(divide='ignore', invalid='ignore'):
                # Accurate Gram determinant via the spherical Heron identity
                # (see _gram_det). The naive difference-of-squares form carries
                # ~1e-07 relative error in near-planar geometry -- enough to flip
                # the sign of a quantity whose true value is ~-2.5e-09 -- so the
                # old code could not tell rounding noise from a genuinely
                # unrealisable angle triple and clamped BOTH to zero. That
                # admitted phantom solutions: triples satisfying Eqs 11-12 to
                # machine precision for which NO hold direction exists, because
                # the spherical triangle inequality is violated. Measured on a
                # near-planar pose pair, EVERY returned solution was of this kind.
                det = _gram_det(M, a1, a2)
                sd = np.maximum(det, 0.0)/(1-M**2)
            # A negative Gram determinant is now trustworthy: reject rather than
            # clamp, so an unrealisable triple cannot reach a caller. Genuine
            # coplanarity sits at det = 0 and still passes. Gate the DETERMINANT
            # and not the quotient -- 1/(1-mu^2) amplifies without bound as the
            # tangents become (anti)parallel (a -4.5e-17 determinant becomes a
            # -2.4e-12 surd), and the determinant is the well-scaled quantity.
            f14 = (R1b*t1h + b + R2b*t2h) * np.sqrt(sd)
            sd_bad = det < -_GRAM_TOL
            res4.append(np.where(
                sd_bad, np.inf,
                np.sqrt((f1-e1)**2 + (f4-e4)**2 + (np.abs(f14)-np.abs(e14))**2)))
            a1_4.append(a1); a2_4.append(a2)
    res4 = np.stack(res4, -1); a1_4 = np.stack(a1_4, -1); a2_4 = np.stack(a2_4, -1)
    k = np.argmin(res4, -1)                          # best-matching angle branch
    res = np.take_along_axis(res4, k[..., None], -1)[..., 0]
    a1b = np.take_along_axis(a1_4, k[..., None], -1)[..., 0]
    a2b = np.take_along_axis(a2_4, k[..., None], -1)[..., 0]
    # The residual is built from R-scale terms (f1 = R1*sin(a1) + b*cos(a1)
    # + R2*tan(a2/2)*(mu + cos(a1))), so it CANNOT be compared against an
    # L-scaled bound: when R >> L the tolerance falls below the residual's own
    # floor and the CORRECT root is rejected (measured: the genuine 30 m root
    # for a 30 m throw at R=573 has res 3.2e-2 vs a 1e-4*L bound of 3e-3).
    # Scale by the characteristic length of the compared quantities so
    # acceptance cannot depend on the R/L ratio.
    # Refine against the ORIGINAL closure equations wherever the eliminated
    # form's root is not already precise (see _clc_refine). Scale-free trigger:
    # the residual relative to the magnitudes being compared.
    denom = np.abs(e1) + np.abs(e4) + np.abs(e14) + R1b + R2b + np.abs(b) + L[:, None]
    need = ok & (res > 1e-9 * denom)
    if need.any():
        b, a1b, a2b = _clc_refine(
            b, a1b, a2b, R1b, R2b, e1, e4, e14, M, need
        )
        res = np.linalg.norm(
            _clc_recon(b, a1b, a2b, R1b, R2b, e1, e4, e14, M), axis=-1
        )
        denom = (np.abs(e1) + np.abs(e4) + np.abs(e14) + R1b + R2b
                 + np.abs(b) + L[:, None])
    # Acceptance. The relative test is the principled one -- the solve is
    # scale-free (the polynomial is formed in units of L), so the bound must be
    # too; an absolute bound tied to any single length made acceptance depend on
    # the L:R ratio. It is UNIONED with the previous radius-scaled bound so this
    # change is strictly ADDITIVE: since refinement only ever lowers a residual
    # (it is accepted per-entry only when it improves), no root that was
    # accepted before can be dropped now, and the newly-precise roots are
    # additionally admitted.
    valid = ok & (
        (res < 1e-6 * denom)
        | (res < 1e-4 * np.maximum(L[:, None], R1b + R2b))
    )
    if bad.any():
        valid[bad] = False                          # degenerate pairs -> use solve_clc_2d
    # subtended_angles returns 2*arctan2(...) in (-2pi, 2pi]; a co-terminal value
    # (same tan(alpha/2), same path) inflates |alpha|. Normalise to the TRUE arc
    # turn in [0, 2pi) so the measured depth -- and any drawing -- is correct.
    a1b = _wrap_turn(a1b)
    a2b = _wrap_turn(a2b)
    md = R1b * a1b + b + R2b * a2b
    return b, a1b, a2b, md, valid


def _near_half_turn(sols):
    """True when any solution has an arc within ``_NEAR_HALF_TURN`` of pi."""
    return any(abs(np.pi - x) < _NEAR_HALF_TURN
               for s in sols for x in (s['alpha1'], s['alpha2']))


def _hold_candidates(psi2, eta1, eta4, eta14, mu, R1, R2):
    """Hold lengths at which a path may close, and those that are real roots.

    The positive roots of Eq. 15, with the real part of a pair that rounding
    has made complex. Near the plane (``eta14`` small) Eq. 15 nearly splits
    into the two biquadratics of Eq. 34 and the square of
    ``eta1 + eta4 + (1 + mu) beta``, and its roots lose half their digits, so
    the roots of the three factors are added. The last is the hold of a path
    that leaves the plane of a flat pose, in two mirror images.
    """
    L = np.sqrt(psi2)
    betas, real = [], []
    flat = abs(eta14) < 1e-9 * L
    if abs(mu) < 1.0 - 1e-9:
        co = np.array(_eq15_coeffs(1.0, eta1/L, eta4/L, mu, R1/L, R2/L))
        if np.isfinite(co).all() and abs(co[10]) > 1e-12 * np.abs(co).max():
            z = _companion_roots(co[:, None])[0] * L
            ok = (np.abs(z.imag) < 0.5 * np.abs(z.real)) & (z.real > 0)
            betas += list(z.real[ok])
            if np.abs(z).min() < 1e-3 * L:      # a hold of 0, either side of it
                betas.append(0.0)
            real += list(z.real[ok & (np.abs(z.imag) < 1e-9 * np.abs(z.real))])
    if 1.0 + mu > 1e-9:
        betas.append(-(eta1 + eta4) / (1.0 + mu))
    K = ((psi2**2 - 4*R1**2*(psi2 - eta1**2) - 4*R2**2*(psi2 - eta4**2))
         + 4*R1**2*R2**2*(1 - mu)**2)
    for sgn in (1, -1):                                    # Eq. 34
        half = psi2 - sgn*2*R1*R2*(1 - mu)
        disc = half**2 - (K - sgn*4*R1*R2*((1 + mu)*psi2 - 2*eta1*eta4))
        for u in (half + np.sqrt(max(disc, 0.0)), half - np.sqrt(max(disc, 0.0))):
            if u > -1e-6 * psi2:
                betas.append(np.sqrt(max(u, 0.0)))
            if abs(u) < 1e-6 * psi2:
                betas.append(0.0)
            if flat and abs(u) < 1e-7 * psi2:  # at the edge of existing
                real.append(0.0)
    betas = np.array(betas, dtype=float)
    return betas[betas >= 0.0], np.array(real, dtype=float)


def _half_angle_roots(A, B, C):
    """Both roots of ``A T^2 + B T + C`` on a new last axis, real part where a
    pair is complex. The larger is formed first and the other from their
    product, so neither is a difference of near equals; the infinite ``T`` of an
    arc of pi comes out as a large number."""
    q = -0.5 * (B + np.copysign(np.sqrt(np.maximum(B*B - 4*A*C, 0.0)), B))
    scale = np.maximum(np.maximum(np.abs(A), np.abs(B)), np.abs(C)) + 1e-300
    tiny = 1e-15 * scale
    first = q / np.where(np.abs(A) < tiny, np.copysign(tiny, A), A)
    second = C / np.where(np.abs(q) < tiny, np.copysign(tiny, q), q)
    return np.stack([first, second], axis=-1)


def _turn_candidates(beta, psi2, eta1, eta4, mu, R1, R2):
    """Both half-angle tangents of each arc at each hold (Eqs. 18-25), as
    ``(T1, T2)`` of shape (n, 2)."""
    psb = psi2 - beta**2
    # scaled by the square of a length so the three terms are of one size
    s1, s2 = 4*R1**2, 4*R2**2
    T1 = _half_angle_roots(
        s1*((eta1 + beta)**2 - R2**2*(1 - mu**2)),
        4*R1*(2*R2**2*(eta1 - mu*eta4) - psb*(eta1 + beta)),
        psb**2 - s2*(psi2 - eta4**2))
    T2 = _half_angle_roots(
        s2*((eta4 + beta)**2 - R1**2*(1 - mu**2)),
        4*R2*(2*R1**2*(eta4 - mu*eta1) - psb*(eta4 + beta)),
        psb**2 - s1*(psi2 - eta1**2))
    return T1, T2


def _length(v):
    return np.sqrt(np.einsum('...i,...i->...', v, v))


def _path_gap(h, beta, s1, s2, t1, t4, dp, R1, R2):
    """Where paths with hold direction ``h`` (n, 3) and hold ``beta`` end,
    less the target, and the half-angle tangents of their arcs.

    The path runs along its tangent polygon: ``R1 T1`` along ``t1``, then
    ``R1 T1 + beta + R2 T2`` along ``h``, then ``R2 T2`` along ``t4``. ``s1``
    and ``s2`` are -1 for an arc that turns through more than pi, whose
    ``T`` is negative.
    """
    def half(sign, t):
        """Tangent of half the turn between ``h`` and ``t``."""
        return sign * (_length(h - t)
                       / np.maximum(_length(h + t), 1e-150))
    T1, T2 = half(s1, t1), half(s2, t4)
    gap = ((R1*T1)[:, None]*(t1 + h) + beta[:, None]*h + (R2*T2)[:, None]*(h + t4)
           - dp)
    return gap, T1, T2


def _close_paths(h, beta, s1, s2, t1, t4, dp, R1, R2, iters=20):
    """Newton on the hold direction and length until the path ends at the
    target. Three equations, three unknowns (two for the direction)."""
    scale = np.linalg.norm(dp) + R1 + R2
    gap, T1, T2 = _path_gap(h, beta, s1, s2, t1, t4, dp, R1, R2)
    size = _length(gap)
    eye = np.eye(3)
    stuck = np.zeros(len(size), bool)
    for _ in range(iters):
        todo = np.nonzero(
            np.isfinite(size) & (size > 1e-13 * scale) & ~stuck)[0]
        if not len(todo):
            break
        hh, T1t, T2t = h[todo], T1[todo], T2[todo]
        # T^2 = (1 - c)/(1 + c) with c = h.t, so dT = -dc / (T (1 + c)^2)
        J = ((R1*T1t + beta[todo] + R2*T2t)[:, None, None]) * eye
        for R, T, t in ((R1, T1t, t1), (R2, T2t, t4)):
            T_safe = np.where(np.abs(T) < 1e-12, np.copysign(1e-12, T), T)
            dT = -t / (T_safe * (0.5 * np.sum((hh + t)**2, axis=-1))**2)[:, None]
            J = J + R * (hh + t)[:, :, None] * dT[:, None, :]
        # two directions across h: one level, and the other across both
        x, y, z = hh.T
        level = np.hypot(x, y)
        upright = level < 1e-3
        e = np.stack([np.where(upright, 0.0, -y), np.where(upright, -z, x),
                      np.where(upright, y, 0.0)], axis=-1)
        e /= _length(e)[:, None]
        g = np.stack([y*e[:, 2] - z*e[:, 1], z*e[:, 0] - x*e[:, 2],
                      x*e[:, 1] - y*e[:, 0]], axis=-1)
        M = np.stack([np.einsum('nij,nj->ni', J, e), np.einsum('nij,nj->ni', J, g),
                      hh * scale], axis=-1)
        ok = np.isfinite(M).all(axis=(1, 2))
        M = np.where(ok[:, None, None], M, eye) + 1e-15 * scale * eye
        try:
            step = np.linalg.solve(M, -gap[todo][..., None])[..., 0]
        except np.linalg.LinAlgError:
            break
        big = _length(step[:, :2])
        step *= np.minimum(1.0, 0.2 / np.maximum(big, 1e-300))[:, None]
        moved = np.zeros(len(todo), bool)

        def take(rest, step, cuts, least=1.0):
            """Move each of ``rest`` by the one of ``cuts`` of its step that
            brings the end of its path nearest the target, if that is below
            ``least`` of the distance now."""
            if not len(rest):
                return
            i = np.repeat(todo[rest], len(cuts))
            k = np.repeat(rest, len(cuts))
            st = np.repeat(step, len(cuts), axis=0) * np.tile(cuts, len(rest))[:, None]
            h_new = h[i] + st[:, :1]*e[k] + st[:, 1:2]*g[k]
            h_new /= _length(h_new)[:, None]
            b_new = beta[i] + st[:, 2]*scale
            gap_n, T1n, T2n = _path_gap(
                h_new, b_new, s1[i], s2[i], t1, t4, dp, R1, R2)
            n = _length(gap_n)
            n = np.where(np.isfinite(n), n, np.inf)
            m = (np.arange(len(rest))*len(cuts)
                 + n.reshape(len(rest), -1).argmin(axis=1))
            hit = n[m] < least * size[todo[rest]]
            m = m[hit]
            j = todo[rest[hit]]
            h[j], beta[j], gap[j], size[j] = h_new[m], b_new[m], gap_n[m], n[m]
            T1[j], T2[j] = T1n[m], T2n[m]
            moved[rest[hit]] = True

        rest = np.flatnonzero(ok)
        take(rest, step[rest], np.ones(1), least=0.5)
        rest = np.flatnonzero(ok & ~moved)
        if len(rest):                           # shorten a step that overshoots
            take(rest, step[rest], 0.5**np.arange(0, 14))
        rest = np.flatnonzero(ok & ~moved)
        rest = rest[size[todo[rest]] < 1e-4 * scale]
        if len(rest):
            # where paths meet, one direction does not change the end of the
            # path: leave it out of the step
            take(rest, np.einsum('nij,nj->ni', np.linalg.pinv(M[rest], rcond=1e-4),
                                 -gap[todo[rest]]), np.ones(1))
        stuck[todo[~moved]] = True
        if not moved.any():
            break
    return h, beta, T1, T2, size


def _short_leg_starts(t1, t4, dp, R1, R2):
    """Starts for the paths of a leg that is short against the radii and
    nearly straight, or ``None`` for any other leg.

    There the roots of Eq. 15 lose their digits, as the radii are the largest
    lengths in it and the leg the smallest. :func:`_second_order_paths` gives
    the paths to second order in the turns, in lengths of the size of the leg,
    and :func:`_close_short_leg` closes them.

    Where a turn or the hold is short, several solutions lie close together
    (some with a hold below 0) and the terms left out can hide one behind
    another. The second-order equations are then solved again with the
    constants that make them exact at a solution found, so its neighbours
    follow.

    Returns the hold directions, the holds and the signs of the two arcs.
    """
    size = np.linalg.norm(dp)
    if size > R1 + R2 or t4 @ t1 < 0.9:
        return None
    d, r1, r2 = dp/size, R1/size, R2/size
    w = t4 - (t4 @ t1)*t1
    ln = float(d @ t1)
    first = _second_order_paths(d - ln*t1, w, ln, r1, r2)
    if first is None:
        return None
    h, b, x1, x2 = _close_short_leg(*first, t1, t4, d, r1, r2)
    u = h - (h @ t1)[:, None]*t1
    short = np.minimum(np.minimum(np.abs(x1), np.abs(x2)), np.abs(b)) < 0.1
    short &= np.abs(x1) + np.abs(b) + np.abs(x2) < 10.0
    _, one = np.unique(np.round(np.column_stack([x1, b, x2])[short], 1),
                       axis=0, return_index=True)
    more = []
    for i in np.flatnonzero(short)[one]:
        n1, n2 = np.linalg.norm(u[i]), np.linalg.norm(w - u[i])
        near = _second_order_paths(
            (x1[i]/2 + b[i] + x2[i]/2)*u[i] + x2[i]/2*w, w, x1[i] + b[i] + x2[i],
            abs(x1[i])/n1 if n1 > 1e-9 else r1, abs(x2[i])/n2 if n2 > 1e-9 else r2)
        if near is not None:
            more.append(near)
    if more:
        found = _close_short_leg(
            *(np.concatenate(v) for v in zip(*more)), t1, t4, d, r1, r2)
        h, b, x1, x2 = (np.concatenate(v) for v in zip((h, b, x1, x2), found))
    ok = b > -1e-6                      # a hold below 0 is no path
    return (h[ok], b[ok]*size,
            np.copysign(1.0, x1[ok]), np.copysign(1.0, x2[ok]))


def _second_order_paths(y, w, ln, r1, r2):
    """The paths of a nearly straight leg to second order in the turns.

    With ``ln`` along the first tangent and ``y`` across it to the target,
    ``u`` and ``w`` the slopes of the hold and of the last tangent, and ``x1``,
    ``x2`` the arc lengths (negative: what a nearly full turn lacks of one)::

        ln = x1 + b + x2
        y = x1 u/2 + b u + x2 (u + w)/2
        |x1| = r1 |u|,  |x2| = r2 |w - u|

    With ``s = (b + ln)/2`` and ``g = x2/2`` the first two give ``u = (y - g
    w)/s``, and the others a quadratic in ``g`` each::

        ((ln - s - g) s)^2 = r1^2 |y - g w|^2 / 4
        (g s)^2 = r2^2 |(s + g) w - y|^2 / 4

    Their resultant is a polynomial in ``s`` alone. Returns ``u, x1, b, x2``,
    or ``None`` where there are none.
    """
    yy, yw, ww = float(y @ y), float(y @ w), float(w @ w)
    mul, add = np.polymul, np.polyadd
    a1, b1, c1 = (np.array([1.0, 0.0, -r1**2*ww/4]),
                  np.array([2.0, -2*ln, 0.0, r1**2*yw/2]),
                  np.array([1.0, -2*ln, ln**2, 0.0, -r1**2*yy/4]))
    a2, b2, c2 = (np.array([1.0, 0.0, -r2**2*ww/4]),
                  r2**2 * np.array([-ww/2, yw/2]),
                  r2**2 * np.array([-ww/4, yw/2, -yy/4]))
    ac = add(mul(a1, c2), -mul(a2, c1))
    ab = add(mul(a1, b2), -mul(a2, b1))
    bc = add(mul(b1, c2), -mul(b2, c1))
    s = np.roots(add(mul(ac, ac), -mul(ab, bc)))
    # where two paths nearly meet, the terms left out can part them into a
    # complex pair or put the hold below 0
    s = s[(np.abs(s.imag) < 0.3*np.abs(s)) & (2*s.real > ln - 0.3)].real
    s = s[np.abs(s) > 1e-9]
    if not len(s):
        return None
    # the root the two quadratics share; where they are the same one, either's
    g = np.concatenate([
        _half_angle_roots(*(np.polyval(v, s) for v in (a1, b1, c1))),
        _half_angle_roots(*(np.polyval(v, s) for v in (a2, b2, c2))),
    ], axis=1)
    s = np.repeat(s, g.shape[1])
    g = g.ravel()
    u = (y - g[:, None]*w) / s[:, None]
    miss = (np.abs(np.abs(g) - r2*_length(w - u)/2)
            + np.abs(np.abs(ln - s - g) - r1*_length(u)/2))
    ok = np.isfinite(miss) & (miss < 0.3) & (_length(u) < 1.0)
    s, g, u = s[ok], g[ok], u[ok]
    return (u, 2*(ln - s - g), 2*s - ln, 2*g) if len(s) else None


def _close_short_leg(u, x1, b, x2, t1, t4, d, r1, r2, iters=12):
    """Newton for the paths of a short leg, in lengths of the leg.

    The length of a turn is that of ``h - t1``, which has no derivative where
    it is 0. With the two turns (``x = 2 R tan(alpha/2)``) as unknowns beside
    the hold ``b`` and its direction ``h``, every equation is a polynomial::

        x1 (t1 + h)/2 + b h + x2 (h + t4)/2 = d
        x1^2 |h + t1|^2 / 4 = r1^2 |h - t1|^2
        x2^2 |h + t4|^2 / 4 = r2^2 |h - t4|^2
        |h| = 1

    Returns the directions, the holds and the two turns.
    """
    eps = 1.0 / max(r1, r2)
    u, w = u/eps, (t4 - t1)/eps                 # h = t1 + eps u
    k1, k2 = (r1*eps)**2, (r2*eps)**2
    n = len(u)
    eye = np.eye(3)
    for _ in range(iters):
        h = t1 + eps*u
        v, p1, p4 = u - w, h + t1, h + t4
        q1, q4 = np.sum(p1**2, axis=1)/4, np.sum(p4**2, axis=1)/4
        J, F = np.zeros((n, 6, 6)), np.empty((n, 6))
        J[:, :3, :3] = eps*(x1/2 + b + x2/2)[:, None, None]*eye
        J[:, :3, 3], J[:, :3, 4], J[:, :3, 5] = p1/2, h, p4/2
        F[:, :3] = (x1[:, None]*p1/2 + b[:, None]*h + x2[:, None]*p4/2 - d)
        J[:, 3, :3] = eps*(x1**2/2)[:, None]*p1 - 2*k1*u
        J[:, 3, 3] = 2*x1*q1
        F[:, 3] = x1**2*q1 - k1*np.sum(u**2, axis=1)
        J[:, 4, :3] = eps*(x2**2/2)[:, None]*p4 - 2*k2*v
        J[:, 4, 5] = 2*x2*q4
        F[:, 4] = x2**2*q4 - k2*np.sum(v**2, axis=1)
        J[:, 5, :3] = 2*h
        F[:, 5] = 2*(u @ t1) + eps*np.sum(u**2, axis=1)
        J[:, :3] /= eps
        F[:, :3] /= eps
        try:
            step = np.linalg.solve(J + 1e-14*np.eye(6), -F[..., None])[..., 0]
        except np.linalg.LinAlgError:
            break
        most = np.abs(step).max(axis=1)
        step *= np.where(np.isfinite(most), np.minimum(1.0, 1.0/np.maximum(
            most, 1e-300)), 0.0)[:, None]
        step = np.nan_to_num(step)
        u, x1, b, x2 = (u + step[:, :3], x1 + step[:, 3], b + step[:, 4],
                        x2 + step[:, 5])
        if np.abs(step).max(initial=0.0) < 1e-13:
            break
    h = t1 + eps*u
    return h / _length(h)[:, None], b, x1, x2


def _solve_paths(p1, t1, p4, t4, R1, R2):
    """Every CLC path of one pose pair, and whether one may be missing.

    Each candidate hold is tried with every pair of arc angles: more than one
    pair can close at one hold. Each candidate is then refined on the path
    itself (:func:`_close_paths`), and kept only where the path ends at the
    target, on the target's side of the plane.
    """
    t1, t4 = np.asarray(t1, float), np.asarray(t4, float)
    dp = np.asarray(p4, float) - np.asarray(p1, float)
    L = float(np.linalg.norm(dp))
    if L == 0.0:
        return [], False
    scale = L + R1 + R2
    mu = float(t1 @ t4)
    eta1, eta4 = float(dp @ t1), float(dp @ t4)
    normal = np.cross(t1, t4)
    s_mu = float(np.linalg.norm(normal))
    eta14 = float(dp @ normal) / s_mu if s_mu > 1e-9 else 0.0
    betas, real = _hold_candidates(L*L, eta1, eta4, eta14, mu, R1, R2)
    sols, stalled = [], False
    if len(betas):
        T1, T2 = _turn_candidates(betas, L*L, eta1, eta4, mu, R1, R2)
        # each turn of one arc with the two that Eq. 11 or 12 then allows the
        # other: at a hold where one quadratic vanishes, the other still holds
        bb = np.repeat(betas, 2)
        T1, T2 = T1.ravel(), T2.ravel()
        T2_of = _half_angle_roots(eta4 + bb + R1*T1*(1 - mu), -2*R2,
                                  eta4 - bb - R1*T1*(1 + mu))
        T1_of = _half_angle_roots(eta1 + bb + R2*T2*(1 - mu), -2*R1,
                                  eta1 - bb - R2*T2*(1 + mu))
        b = np.tile(np.repeat(bb, 2), 2)
        T1, T2 = (np.concatenate([np.repeat(T1, 2), T1_of.ravel()]),
                  np.concatenate([T2_of.ravel(), np.repeat(T2, 2)]))
        out = -(eta1 + eta4) / (1.0 + mu) if s_mu > 1e-6 else 0.0
        if out > 0:
            # a path that leaves the plane of a flat pose: the middle side of
            # its polygon vanishes, so the other two alone make p4 - p1
            b = np.append(b, out)
            T1 = np.append(T1, (eta1 - mu*eta4) / (s_mu**2 * R1))
            T2 = np.append(T2, (eta4 - mu*eta1) / (s_mu**2 * R2))
        if s_mu <= 1e-6:
            # parallel tangents: the turns are equal, or make up a full or a
            # half turn, and Eq. 11 is then a quadratic in T1 alone
            for rho in (R1 + R2, R1 - R2):
                A, half = eta1 + betas, np.sqrt(
                    np.maximum(rho**2 + betas**2 - eta1**2, 0.0))
                q = rho + np.copysign(half, rho)
                with np.errstate(divide='ignore', invalid='ignore'):
                    T = np.concatenate([q/A, (eta1 - betas)/q])
                    other = T if mu > 0 else -1.0/T
                    other = other if rho == R1 + R2 else -other
                ok = np.isfinite(T) & np.isfinite(other)
                b = np.append(b, np.tile(betas, 2)[ok])
                T1, T2 = np.append(T1, T[ok]), np.append(T2, other[ok])
        S = R1*T1 + b + R2*T2
        # the hold direction from the closed polygon, and, where the polygon's
        # middle side vanishes, from its angles with t1 and t4, both ways
        seeds = [(dp - (R1*T1)[:, None]*t1 - (R2*T2)[:, None]*t4)
                 * np.sign(S + 1e-300)[:, None]]
        c1, c2 = (1 - T1**2)/(1 + T1**2), (1 - T2**2)/(1 + T2**2)
        if s_mu > 1e-6:
            x, y = (c1 - mu*c2)/s_mu**2, (c2 - mu*c1)/s_mu**2
            flat = x[:, None]*t1 + y[:, None]*t4
            up = np.sqrt(np.maximum(1 - np.sum(flat**2, axis=-1), 0.0))[:, None]
            seeds += [flat + up*normal/s_mu, flat - up*normal/s_mu]
        else:                       # parallel tangents: any plane through them
            side = np.cross(t1, np.eye(3)[np.argmin(np.abs(t1))])
            side /= np.linalg.norm(side)
            seeds.append(c1[:, None]*t1 + np.sqrt(1 - c1**2)[:, None]*side)
        h = np.concatenate(seeds)
        size = _length(h)
        h = h / np.where(size > 0, size, 1.0)[:, None]
        k = len(seeds)
        b, T1, T2 = np.tile(b, k), np.tile(T1, k), np.tile(T2, k)
        s1, s2 = np.copysign(1.0, T1), np.copysign(1.0, T2)
        with np.errstate(all='ignore'):
            gap = _length(_path_gap(h, b, s1, s2, t1, t4, dp, R1, R2)[0])
            # a path starts near to closing; the others, from pairs of turns
            # that do not belong together, lead nowhere
            near = (size > 0) & (gap < 1e-3 * scale)
            start = _short_leg_starts(t1, t4, dp, R1, R2)
            if start is not None and L < 0.3 * min(R1, R2):
                near &= h @ t1 < 0.99           # the others are in ``start``
            h, b, s1, s2 = h[near], b[near], s1[near], s2[near]
            if start is not None:
                h, b = np.concatenate([h, start[0]]), np.append(b, start[1])
                s1, s2 = np.append(s1, start[2]), np.append(s2, start[3])
            # many starts of one path are alike: one of them is enough. On a
            # short leg the directions of its paths differ by little
            fine = max(1.0, (R1 + R2) / (2*L))
            _, one = np.unique(
                np.round(np.column_stack([h*fine, b/L, s1, s2]), 4),
                axis=0, return_index=True)
            h, b, s1, s2 = h[one], b[one], s1[one], s2[one]
            h, b, T1, T2, gap = _close_paths(h, b, s1, s2, t1, t4, dp, R1, R2)
        # a turn just below 0 is no turn and not a full one; the same path with
        # its turn at or above 0 comes first
        none1, none2 = ((T < 0) & (-R*T < 1e-6*scale)
                        for R, T in ((R1, T1), (R2, T2)))
        a1 = np.where(none1, 0.0, np.mod(2*np.arctan(T1), 2*np.pi))
        a2 = np.where(none2, 0.0, np.mod(2*np.arctan(T2), 2*np.pi))
        for i in np.lexsort((gap, none1 | none2)):
            if not gap[i] < 1e-10 * scale:
                continue
            if max(abs(T1[i]), abs(T2[i])) > 1e6:
                continue        # T of a half turn is the ratio of two roundings
            if b[i] < 0 and _length(_path_gap(       # a hold of 0, rounded
                    h[i:i+1], np.zeros(1), s1[i:i+1], s2[i:i+1],
                    t1, t4, dp, R1, R2)[0])[0] > 1e-9 * scale:
                continue
            _add_path(sols, max(float(b[i]), 0.0), float(a1[i]), float(a2[i]),
                      h[i].copy(), R1, R2, scale)
        # one that all but ends at the target, and is none of the paths found
        for i in np.flatnonzero((gap >= 1e-10*scale) & (gap < 1e-4*L) & (b >= 0)):
            stalled |= not any(
                abs(s['beta'] - b[i]) < 1e-2*L
                and _length(s['hold_vec'] - h[i]) < 1e-2*L/(R1 + R2)
                for s in sols)
    for beta, a1, a2, hold in _half_turn_paths(t1, t4, dp, mu, eta1, R1, R2, scale):
        _add_path(sols, beta, a1, a2, hold, R1, R2, scale)
    sols.sort(key=lambda s: s['total_md'])
    found = np.array([s['beta'] for s in sols])
    missing = any(
        not len(found) or np.abs(found - r).min() > 1e-4 * scale for r in real)
    return sols, missing or stalled or _near_half_turn(sols)


def _half_turn_paths(t1, t4, dp, mu, eta1, R1, R2, scale):
    """Paths with an arc of exactly pi, which have no ``tan(alpha/2)``.

    The hold is then straight back along the tangent at that arc's other end.
    Where the other arc is not a half turn its plane is fixed, and the offset
    left over must be the diameter of the half turn. Two half turns need
    parallel tangents; both planes are free, so the two diameters make any
    offset from their difference to their sum.
    """
    tol = 1e-9 * scale
    if mu > 1 - 1e-9:
        off = np.linalg.norm(dp - eta1*t1)
        if (eta1 <= tol and 2*abs(R1 - R2) - tol <= off <= 2*(R1 + R2) + tol):
            yield max(-eta1, 0.0), np.pi, np.pi, -t1
        return

    def other_arc(frm, to, R):
        """Turns from one direction to another, and where each arc ends."""
        side = to - (to @ frm)*frm
        s = np.linalg.norm(side)
        if s < 1e-9:                                    # no turn at all
            yield 0.0, np.zeros(3)
            return
        a = float(np.arctan2(s, to @ frm))
        for turn, u in ((a, side/s), (2*np.pi - a, -side/s)):
            yield turn, R*(np.sin(turn)*frm + (1 - np.cos(turn))*u)

    for first in (True, False):
        # the second case is the first run backwards from the target
        half, full = (t1, t4) if first else (-t4, -t1)
        R_half, R_full = (R1, R2) if first else (R2, R1)
        d = dp if first else -dp
        for turn, end in other_arc(-half, full, R_full):
            left = d - end
            beta = -float(left @ half)
            across = np.linalg.norm(left + beta*half)
            if beta >= -tol and abs(across - 2*R_half) <= tol:
                a1, a2 = (np.pi, turn) if first else (turn, np.pi)
                yield max(beta, 0.0), a1, a2, (-t1 if first else -t4)


def _add_path(sols, beta, a1, a2, hold, R1, R2, scale):
    """Append a path unless it is there: mirror images have one entry."""
    for s in sols:
        if (abs(s['beta'] - beta) < 1e-6 * scale
                and R1 * abs(s['alpha1'] - a1) < 1e-6 * scale
                and R2 * abs(s['alpha2'] - a2) < 1e-6 * scale):
            return
    sols.append(dict(beta=beta, alpha1=a1, alpha2=a2,
                     total_md=R1*a1 + beta + R2*a2, hold_vec=hold))


# TODO (max-radius solver): when no renderable CLC exists at the given radii,
# the useful follow-up is NOT the beta=0 critical (minimum) radius but the
# GENTLEST feasible curve -- the LARGEST radius for which a valid CLC exists with
# both arc doglegs <= pi (a > pi arc is a non-physical loop the min-curve renderer
# can't draw). That is the proper analytic replacement for the old iterative
# auto-tighten: maximise R subject to "a CLC exists AND max(alpha1, alpha2) <= pi".
# The binding constraint at the maximum is an arc dogleg hitting pi (or beta -> 0),
# expressible via the same Eq.15 coefficients. Symmetric R1=R2=R is a clean solve;
# asymmetric is along a fixed R1:R2 ratio (or a bounded 2D search). Until then,
# Connector raises on no-CLC-at-design-radii and the caller sweeps R themselves.
# Follow-up: once this solver exists, give Connector an opt-in (e.g.
# on_infeasible='raise' | 'max_radius') to RETURN the max-radius solution (or its
# radius) instead of raising when the target is infeasible at the design DLS.
def solve_clc(p1, t1, p4, t4, R1, R2=None, return_all=False):
    """Solve the CLC point-to-target problem for a single station pair.

    Main entry point, for any pair: the roots of the general form (Eq. 15) and
    of the flat and parallel forms (Eq. 34) are all tried, so the caller need
    not pre-classify.

    Parameters
    ----------
    p1, t1 : (3,) array_like
        Kickoff position and unit tangent (N, E, V); ``t1`` is a unit vector.
    p4, t4 : (3,) array_like
        Target position and unit tangent.
    R1, R2 : float
        First / second arc radii. ``R2`` defaults to ``R1`` (symmetric arcs).
        Unit-agnostic, so long as positions and radii share one length unit
        (e.g. all metres, or all feet).
    return_all : bool, default False
        If False, return only the shortest (minimum measured-depth) solution.
        If True, return every valid CLC solution.

    Returns
    -------
    dict or list of dict or None
        ``return_all=False``: the shortest solution as a dict with keys ``beta``
        (tangent / hold length), ``alpha1``, ``alpha2`` (arc doglegs, radians,
        in [0, 2 pi)), ``total_md`` (measured depth) and ``hold_vec`` (unit
        direction of the hold); ``None`` if no CLC exists.
        ``return_all=True``: list of such dicts, shortest first.

        Every path returned ends at the target. An arc that lacks less than
        ``2e-6 * (|p4 - p1| + R1 + R2)`` of a full circle is returned as no
        arc, and the path then misses by up to that length (2.3 mm at radii
        of 573 m). Where the pose pair is flat
        (``p4 - p1``, ``t1`` and ``t4`` in one plane) a path can leave the
        plane; it then has a mirror image, and the two have one entry.

        Each dict also carries ``possibly_incomplete`` (bool), the same for
        every solution of the call: True when a returned arc turns within
        1 degree of pi, a real root of Eq. 15 gave no path, or a path was
        followed to near the target and not to it. The short path can be the
        one missing where a turn and the hold are each below about 1/1000 of
        the leg.

    Notes
    -----
    More than one path can have the same hold length, so each root of Eq. 15
    is tried with every pair of arc angles.

    A path with an arc dogleg within about 0.1 degree of pi can be left out,
    and another path returned in its place: ``tan(alpha/2)`` is singular at
    ``alpha = pi``. An arc of exactly pi is solved directly. Where
    ``possibly_incomplete`` is True, the returned set is not proven to hold
    every solution.

    ``hold_vec`` with the turns gives the path, without ``tan(alpha/2)``. The
    plane of an arc of exactly pi is not given by it, and has to be taken from
    the target.
    """
    R2 = R1 if R2 is None else R2
    sols, flag = _solve_paths(p1, t1, p4, t4, float(R1), float(R2))
    for s in sols:
        s['possibly_incomplete'] = flag
    if return_all:
        return sols
    return sols[0] if sols else None


def solve_clc_2d(p1, t1, p4, t4, R1, R2=None, return_all=False):
    """Flat (``eta14 = 0``) and parallel (``mu = +-1``) pairs.

    Eq. 15 is there ``(eta1 + eta4 + (1 + mu) beta)^2`` times the two
    biquadratics of Eq. 34 (the two arc senses, Figs. 10 and 11). The first
    factor is the hold of a path that leaves the plane. :func:`solve_clc`
    tries all three for every pair, so this is the same call.

    return_all=False (default): the shortest solution dict, or None.
    return_all=True: list of all solution dicts, shortest first.
    """
    return solve_clc(p1, t1, p4, t4, R1, R2, return_all=return_all)


def _max_radius_2d(p1, t1, p4, t4, ratio):
    """Maximum radius for the parallel-tangent (|mu|=1) case.

    The general form carries a 1/sqrt(1-mu^2) and is singular here.

    Parallel, same direction (``mu = +1``): with the target ``a = dp.t1`` ahead
    and ``h`` to the side, the edge is the S-shaped biarc, two opposite arcs of
    equal dogleg ``alpha = 2 atan2(h, a)``, closing where
    ``(R1 + R2)(sin alpha, 1 - cos alpha) = (a, h)``:
    ``R1 = (a^2 + h^2) / (2 h (1 + ratio))``. A target on the entry tangent
    ahead (``h = 0``) is reached by a straight hold at every radius:
    ``radius = inf``. A target level with or behind the kickoff (``a <= 0``) is
    reached only with doglegs of exactly ``pi``, which a minimum-curvature
    station pair cannot represent: ``None``.

    Antiparallel (``mu = -1``): bisect the feasibility edge -- the largest R for
    which the planar solve has a solution with both arc doglegs <= pi
    (``solve_clc_2d`` also returns >pi loops, so filter) -- after growing the
    upper bracket until it is infeasible.
    """
    pi = np.pi + 1e-9
    t1a = np.asarray(t1, float)
    dp = np.asarray(p4, float) - np.asarray(p1, float)
    L = float(np.linalg.norm(dp))
    if float(t1a @ np.asarray(t4, float)) > 0:          # parallel, same direction
        a = float(dp @ t1a)
        h = float(np.linalg.norm(dp - a * t1a))
        if a <= 0:
            return None
        if h <= 1e-12 * L:                               # straight ahead
            return dict(radius=np.inf, radius2=np.inf, beta=a, alpha1=0.0,
                        alpha2=0.0, total_md=a)
        R = (a * a + h * h) / (2.0 * h * (1.0 + ratio))
        alpha = 2.0 * float(np.arctan2(h, a))
        return dict(radius=R, radius2=ratio * R, beta=0.0, alpha1=alpha,
                    alpha2=alpha, total_md=(1.0 + ratio) * R * alpha)

    def feas(R):
        return [s for s in solve_clc_2d(p1, t1, p4, t4, R, ratio * R, return_all=True)
                if s['alpha1'] <= pi and s['alpha2'] <= pi]

    lo, hi = 1e-3 * L, 5.0 * L
    if not feas(lo):
        return None
    for _ in range(60):                                  # grow until infeasible
        if not feas(hi):
            break
        lo, hi = hi, 2.0 * hi
    else:
        return None
    for _ in range(60):
        mid = 0.5 * (lo + hi)
        if feas(mid):
            lo = mid
        else:
            hi = mid
    # the edge can be a half turn, with the other arc gone: there a diameter
    # is the whole offset
    a = float(dp @ t1a)
    h = float(np.linalg.norm(dp - a * t1a))
    lo = max([lo] + [R for R in (h / 2.0, h / (2.0 * ratio)) if R > lo and feas(R)])
    R = lo                                               # largest feasible R found
    sols = feas(R)
    if not sols:
        return None
    s = min(sols, key=lambda x: x['total_md'])
    return dict(radius=R, radius2=ratio * R, beta=s['beta'],
                alpha1=s['alpha1'], alpha2=s['alpha2'], total_md=s['total_md'])


def max_radius(p1, t1, p4, t4, ratio=1.0):
    """Largest radius admitting a valid CLC — the gentlest feasible curve.

    The point-to-target CLC is reachable with both arc doglegs ``<= pi`` only up
    to a maximum radius; beyond it the target is reachable only by a ``> pi``
    (loop) arc, which the minimum-curvature renderer cannot draw. That maximum is
    the ``beta = 0`` (curve-curve / biarc) boundary, where the hold vanishes —
    equivalently the largest root of the constant coefficient ``c0`` of the
    Eq. 15 whose biarc has both doglegs ``<= pi``. This is the analytic
    form of the classical "critical radius": the gentlest curvature that still
    reaches the target. A caller can fall back to it when no CLC exists at the
    design radii, instead of iterating the radius down.

    Parameters
    ----------
    p1, t1, p4, t4 : (3,) array_like
        Kickoff / target positions and unit tangents (N, E, V).
    ratio : float, default 1.0
        ``R2 / R1``. ``1.0`` is symmetric radii; otherwise the second radius
        scales with the first along this ratio.

    Returns
    -------
    dict or None
        ``radius`` (R1), ``radius2`` (R2), ``beta`` (0.0), ``alpha1``, ``alpha2``
        (biarc doglegs, radians) and ``total_md``; ``None`` if no feasible biarc
        exists (the target is unreachable under the ``pi`` constraint). A target
        straight ahead on parallel tangents is reached at every radius:
        ``radius`` and ``radius2`` are ``inf``, ``beta`` is the distance and the
        doglegs are 0. On parallel tangents a target level with or behind the
        kickoff is reached only with doglegs of exactly ``pi``, which a
        minimum-curvature station pair cannot represent, so it returns ``None``.

    Notes
    -----
    Closed-form CONDITION of Sawaryn (2021, SPE-204111-PA) -- the roots of c0 --
    located by a bracketing scan plus Brent, so the condition is analytic but its
    solution is not iteration-free. Parallel
    tangents (``|mu| = 1``), where the general form is singular, take the
    closed-form S-curve edge (same direction) or a 2D feasibility bisection
    (antiparallel, :func:`solve_clc_2d`). See :func:`solve_clc` for the
    general (fixed-design-radius) solve.
    """
    mu = float(np.asarray(t1, float) @ np.asarray(t4, float))
    if abs(mu) > 1 - 1e-9:                  # parallel tangents: general form singular
        return _max_radius_2d(p1, t1, p4, t4, ratio)
    psi2, e1, e4, e14, mu = _scalars(p1, t1, p4, t4)
    L = np.sqrt(psi2)

    def _c0(R):
        return _eq15_coeffs(1.0, e1 / L, e4 / L, mu, R / L, ratio * R / L)[0]

    # c0 = 0 IS A CLOSED FORM, not a search.
    #
    # c0 contains R1 and R2 only at EVEN powers -- the monomials present are
    # exactly R1^{0,2,4} x R2^{0,2,4} -- so with R2 = ratio*R1 and u = R**2 the
    # condition c0(R) = 0 is an exact QUARTIC in u, with closed-form roots. An
    # earlier ruling here said c0 was "not low-degree in R, so bracket and bisect
    # the evaluated function": that came from fitting in R, where a degree-8
    # Vandermonde over R = 50..3000 spans 13 orders of magnitude and fails
    # NUMERICALLY -- the failure was mistaken for a property of the algebra. In
    # u the same structure is degree 4, well scaled, and exact.
    #
    # The quartic is also MORE accurate than evaluating c0 directly. Against
    # 60-digit arithmetic at R/L ~ 10, mu ~ 0.9975: quartic 2.6e-8 relative,
    # direct float64 c0 4.5e-7 -- the ~4000-term expansion loses digits, which is
    # the same cancellation that made the old bracketing search fail at all.
    #
    # Coefficients MUST be evaluated in w = 1 - mu, never in mu: the leading
    # coefficient carries w**2 and vanishes as the poses approach collinear, so
    # from mu it degenerates into cancellation noise (measured a4 ~ +/-5.7e-14
    # sign-flipping against a0 = 2.0, which corrupts every root -- one row whose
    # true u was 5921 returned -1708 +/- 2000i). For unit tangents
    # 1 - t1.t4 == |t1 - t4|**2 / 2 exactly, so w is computed that way.
    #
    # Closed form + coefficient extraction contributed at the project owner's
    # direction; their 63 pinned fixtures are the acceptance test.
    t1a, t4a = np.asarray(t1, float), np.asarray(t4, float)
    w = 0.5 * float((t1a - t4a) @ (t1a - t4a))          # == 1 - mu, exactly

    def _admissible(R):
        """Best-closing branch pair at R with BOTH arcs <= pi, else (None, None).

        The constraint is applied INSIDE the selection, not to the winner of an
        unconstrained one, so a row whose best-residual branch is a long-way
        member is not rejected when an admissible branch also closes there.
        """
        a1s, a2s = subtended_angles(0.0, psi2, e1, e4, e14, mu, R, ratio * R)
        bestr, ang = np.inf, None
        for x1 in a1s:
            for x2 in a2s:
                m1, m2 = x1 % (2 * np.pi), x2 % (2 * np.pi)
                if not (m1 <= np.pi + 1e-9 and m2 <= np.pi + 1e-9):
                    continue
                f = forward(x1, x2, 0.0, mu, R, ratio * R)
                if f is None:
                    continue
                r = max(abs(f[0] - e1), abs(f[1] - e4),
                        abs(abs(f[2]) - abs(e14))) / L
                if r < bestr:
                    bestr, ang = r, (m1, m2)
        return ang if ang is not None else (None, None)

    def _closure(R):
        a1s, a2s = subtended_angles(0.0, psi2, e1, e4, e14, mu, R, ratio * R)
        out = np.inf
        for x1 in a1s:
            for x2 in a2s:
                if not (x1 % (2 * np.pi) <= np.pi + 1e-9
                        and x2 % (2 * np.pi) <= np.pi + 1e-9):
                    continue
                f = forward(x1, x2, 0.0, mu, R, ratio * R)
                if f is None:
                    continue
                out = min(out, max(abs(f[0] - e1), abs(f[1] - e4),
                                   abs(abs(f[2]) - abs(e14))) / L)
        return out

    def _polish(R):
        """Short refinement of a closed-form root. Adopts only improvements.

        Still needed: the LOWER quartic coefficients cancel as the invariants
        approach +/-1, leaving a seed error of 4e-6..2e-3 in the worst rows. Far
        less work than the old search -- three narrow windows, not a bracket hunt.
        """
        # Windows start WIDE. At mu -> 1 the admissible region can sit tens of
        # percent from the root, not ppm: a ladder starting at 1e-2 never reaches
        # it and every one of a consumer's 7 reported false-None cases died here.
        # And the search must tolerate an INFEASIBLE start -- the root itself
        # often has no admissible branch, so `_closure` is inf there. Treat inf as
        # a large finite sentinel (a standard batch convention) so the
        # ternary can descend out of the infeasible region instead of comparing
        # inf <= inf and shrinking arbitrarily.
        def _cl(R_):
            c = _closure(R_)
            return 1e30 if not np.isfinite(c) else c

        bR, br = R, _closure(R)
        for wdw in (0.9, 0.5, 0.2, 1e-1, 1e-2, 1e-5, 1e-8):
            lo_w, hi_w = bR * (1 - wdw), bR * (1 + wdw)
            for _ in range(30):
                m1 = lo_w + (hi_w - lo_w) / 3.0
                m2 = hi_w - (hi_w - lo_w) / 3.0
                if _cl(m1) <= _cl(m2):
                    hi_w = m2
                else:
                    lo_w = m1
            cand = 0.5 * (lo_w + hi_w)
            rc = _closure(cand)
            if np.isfinite(rc) and (not np.isfinite(br) or rc < br):
                bR, br = cand, rc
        return bR, br

    coef = [float(x) for x in
            _eq15_c0_quartic(1.0, e1 / L, e4 / L, w, ratio)]
    sc = max(abs(x) for x in coef) or 1.0
    coef = [x / sc for x in coef]
    # Degeneracy must be judged RELATIVELY. The leading coefficient carries w**2,
    # so at mu > 0.999994 it collapses to |a4|/max|a| ~ 1e-21..1e-24 -- still
    # nonzero, so an `abs(coef[4]) > 0` test happily solves a quartic whose
    # companion matrix is hopeless and returns garbage or complex roots. Deflate
    # to the true working degree instead.
    deg = 4
    while deg > 1 and abs(coef[deg]) < 1e-12:
        deg -= 1
    roots = np.roots(np.array(coef[deg::-1]))
    cands = sorted((r.real for r in roots
                    if abs(r.imag) <= 1e-8 * max(1.0, abs(r.real))
                    and r.real > 0), reverse=True)

    best = None
    for v in cands:
        R, res = _polish(L * np.sqrt(v))
        if not np.isfinite(res) or res >= 1e-4:
            continue
        a1, a2 = _admissible(R)
        if a1 is None:
            continue
        if best is None or R > best["radius"]:          # the MAXIMUM radius
            best = dict(radius=R, radius2=ratio * R, beta=0.0,
                        alpha1=a1, alpha2=a2,
                        total_md=R * a1 + ratio * R * a2, closure=res)
    if best is not None:
        return best

    # No acceptable quartic root. The lower coefficients cancel as the invariants
    # approach +/-1, so a seed can be lost entirely -- locate the basin
    # geometrically and polish into it. A sweep ALONE cannot do this (the closure
    # basin is orders of magnitude narrower than any practical grid), hence sweep
    # THEN polish. Strictly additive: only runs when the closed form yields
    # nothing, so it cannot perturb a row the quartic already answers.
    sweep = np.geomspace(0.05 * L, 400.0 * L, 400)  # grid-lint: ok seeds, _polish converges
    sres = np.array([_closure(r) for r in sweep])
    if not np.any(np.isfinite(sres)):
        return None
    for j in sorted(np.argsort(np.where(np.isfinite(sres), sres, np.inf))[:5],
                    reverse=True):
        R, res = _polish(float(sweep[j]))
        if not np.isfinite(res) or res >= 1e-4:
            continue
        a1, a2 = _admissible(R)
        if a1 is None:
            continue
        if best is None or R > best["radius"]:
            best = dict(radius=R, radius2=ratio * R, beta=0.0,
                        alpha1=a1, alpha2=a2,
                        total_md=R * a1 + ratio * R * a2, closure=res)
    return best


# A landing root is accepted only if its biarc closes: the middle tangent v
# must be a unit vector and make the subtended angles with t1 and t4 (see
# _landing_closure). Genuine landings close to rounding level: worst 2.7e-12 over
# 511 roots of 300 random scenes (a third of them near-parallel), and 7.1e-10 on
# a near-parallel line passing 1 cm from p1 with doglegs of 3 and 4 mrad. 1e-6
# leaves three orders of magnitude above that, and still rejects any candidate
# that is not a biarc (a middle tangent off unit length by more than 1 ppm).
_LANDING_CLOSURE_TOL = 1e-6


def _landing_closure(delta, t1, t4, a1, a2, R1, R2):
    """Biarc closure residual of a landing candidate (beta = 0).

    The middle tangent is ``v = (delta - R1 T1 t1 - R2 T2 t4) / (R1 T1 + R2 T2)``
    with ``T = tan(alpha/2)``: by construction the two arcs then reach
    ``p1 + delta``. The biarc is genuine only if ``v`` is a unit vector and the
    arcs turn ``t1 -> v`` and ``v -> t4`` through ``alpha1`` and ``alpha2``.
    Returns the largest violation of the three, or ``inf`` if ``v`` is undefined.
    """
    T1, T2 = np.tan(a1 / 2), np.tan(a2 / 2)
    denom = R1 * T1 + R2 * T2
    if abs(denom) < 1e-12:
        return np.inf
    v = (delta - R1 * T1 * t1 - R2 * T2 * t4) / denom
    nv = float(np.linalg.norm(v))
    if nv == 0.0:
        return np.inf
    u = v / nv
    return max(abs(nv - 1.0),
               abs(float(t1 @ u) - np.cos(a1)),
               abs(float(u @ t4) - np.cos(a2)))


def _poly_newton(co, x, iters=8):
    """Polish a real root ``x`` of ``sum(co[n] x**n)``; adopts only improvements."""
    def _pd(z):
        p, d = 0.0, 0.0
        for c in co[::-1]:
            d = d * z + p
            p = p * z + c
        return p, d

    best, (pb, _) = x, _pd(x)
    for _ in range(iters):
        p, d = _pd(x)
        if d == 0.0:
            break
        x = x - p / d
        px, _ = _pd(x)
        if abs(px) < abs(pb):
            best, pb = x, px
        else:
            break
    return best


def solve_clc_landing(p1, t1, p0, t4, R1, R2=None, return_all=False):
    """Land onto a LINE target: p4 = p0 + k*t4, solving for the scalar k.

    The *landing* problem (Sawaryn 2021, Appendix C):
    the target is not a fixed point but any point on the line through ``p0`` in
    direction ``t4``; the free parameter is the along-line distance ``k``, and the
    connection is a biarc (``beta = 0``). On that line the invariants collapse to
    low-order functions of ``k`` (Eqs. C-8/C-13/C-17):
    ``eta1 = eps1 + mu*k``, ``eta4 = eps4 + k``, ``eta14 = eps14`` (constant),
    ``psi^2 = psi0^2 + 2*eps4*k + k^2``, with ``eps* = (p0 - p1).<basis>``.
    Substituting these into the biarc condition ``c0 = 0`` (the constant
    coefficient of Eq. 15) gives a degree-10 polynomial in ``k``
    (Eq. 44) whose roots are the landing distances.

    The polynomial is formed explicitly and all its roots are taken at once as
    companion-matrix eigenvalues, each real root then polished by Newton steps
    on the polynomial. It is written in ``s = k + eps4``, the distance from the
    foot of the perpendicular from ``p1`` to the line, where
    ``eta4 = s``, ``psi^2 = h^2 + s^2``, ``eta1 = m + mu*s`` with
    ``h^2 = |(p0 - p1) x t4|^2`` and ``m = (p0 - p1).(t1 - mu*t4)``; its
    coefficients are evaluated in ``w = 1 - mu`` (computed as
    ``|t1 - t4|^2 / 2``), never in ``mu``. This keeps the coefficients accurate
    when the line passes close to ``p1`` nearly parallel to ``t1``, where the
    roots crowd together. See ``welleng/_landing_c0_poly.py``.

    The rationalised condition ``c0 = 0`` also has roots that belong to no
    biarc. Each root is kept only if its biarc closes: the middle tangent
    ``v = (delta - R1 T1 t1 - R2 T2 t4) / (R1 T1 + R2 T2)``,
    ``T = tan(alpha/2)``, ``delta = p0 + k t4 - p1``, must be a unit vector
    turning from ``t1`` by ``alpha1`` and into ``t4`` by ``alpha2``, to within
    ``_LANDING_CLOSURE_TOL``. Roots are sought for ``1e-6 <= k <= kmax``,
    ``kmax = 4 (|p0 - p1| + R1 + R2)``.

    Parameters
    ----------
    p1, t1 : (3,) array_like
        Kickoff position and unit tangent (N, E, V).
    p0, t4 : (3,) array_like
        The landing line: ``p0`` is its anchor (the ``k = 0`` base point) and
        ``t4`` its unit direction. Named ``p0`` (not ``p4``) because the target
        point ``p4 = p0 + k*t4`` is the *solved* output, not an input.
    R1, R2 : float
        Arc radii; ``R2`` defaults to ``R1``.
    return_all : bool, default False
        False -> the shortest feasible landing (both biarc doglegs <= pi) as a
        dict, or ``None``. True -> every landing root, feasible-first then by MD.

    Returns
    -------
    dict or list of dict or None
        Each dict: ``k`` (along-line distance), ``p4`` (landing point), ``beta``
        (0.0), ``alpha1``, ``alpha2`` (biarc doglegs, radians), ``total_md``.
    """
    R2 = R1 if R2 is None else R2
    p1, t1, p0, t4 = (np.asarray(a, float) for a in (p1, t1, p0, t4))
    mu = float(t1 @ t4)
    w = 0.5 * float((t1 - t4) @ (t1 - t4))             # == 1 - mu, exactly
    d0 = p0 - p1
    eps4 = float(d0 @ t4)
    eps14 = (0.0 if abs(mu) > 1 - 1e-9
             else float(d0 @ np.cross(t1, t4)) / np.sqrt(1 - mu**2))
    psi0_2 = float(d0 @ d0)
    cr = np.cross(d0, t4)
    h2 = float(cr @ cr)                                 # psi^2 at s = 0
    m = float(d0 @ (t1 - t4)) + w * eps4                # eta1 at s = 0

    kmax = 4.0 * (np.sqrt(psi0_2) + R1 + R2)
    S = np.sqrt(psi0_2) + R1 + R2                       # length scale
    co = np.array([float(c) for c in
                   _landing_c0_poly(m / S, h2 / S**2, w, R1 / S, R2 / S)])
    co = co / (np.max(np.abs(co)) or 1.0)
    deg = 10
    while deg > 0 and abs(co[deg]) <= 1e-15:            # mu = -1: a10 = 1 + mu
        deg -= 1
    co = co[:deg + 1]
    roots = np.roots(co[::-1]) if deg > 0 else np.array([])

    ks = []
    for r in roots:
        if abs(r.imag) > 1e-6 * max(1.0, abs(r.real)):
            continue
        k = S * _poly_newton(co, float(r.real)) - eps4
        if not (1e-6 <= k <= kmax):
            continue
        if any(abs(k - q) <= 1e-9 * S for q in ks):     # a pair polished together
            continue
        ks.append(k)

    sols = []
    for k in ks:
        s = k + eps4
        psi2 = h2 + s * s
        g1, g4 = m + mu * s, s
        a1s, a2s = subtended_angles(0.0, psi2, g1, g4, eps14, mu, R1, R2)
        # Branch selection by biarc closure (see _landing_closure), not the
        # forward-residual: at the razor-edge forward()'s Eq. 13 surd sits at
        # +/-1e-16 and can reject the true branch on rounding.
        best = (np.inf, None, None)
        delta = (p0 + k * t4) - p1
        for x1 in a1s:
            for x2 in a2s:
                r = _landing_closure(delta, t1, t4, x1, x2, R1, R2)
                if r < best[0]:
                    best = (r, x1, x2)
        if best[1] is None or not best[0] <= _LANDING_CLOSURE_TOL:
            continue
        a1, a2 = best[1] % (2 * np.pi), best[2] % (2 * np.pi)
        sols.append(dict(k=float(k), p4=p0 + k * t4, beta=0.0,
                         alpha1=a1, alpha2=a2, total_md=R1 * a1 + R2 * a2))
    sols.sort(key=lambda s: (not (s['alpha1'] <= np.pi + 1e-9 and s['alpha2'] <= np.pi + 1e-9),
                             s['total_md']))
    if return_all:
        return sols
    feas = [s for s in sols if s['alpha1'] <= np.pi + 1e-9 and s['alpha2'] <= np.pi + 1e-9]
    return feas[0] if feas else None


# ---------------------------------------------------------------------------
# Landing into a target REGION (a Target zone), final tangent fixed.
#
# The line landing (``solve_clc_landing``) frees the landing point along a line
# and exits along that line. A 2D/3D region has no single direction, so here the
# final tangent ``t4`` is given (fixed) and only the landing POSITION is free,
# within the target. The result is the minimum-measured-depth CLC that reaches
# any point of the region with that final tangent.
#
# There is no single-formula solution: even the point-to-target CLC reduces to a
# degree-10 polynomial (Eq. 15), and constraining the landing to a region adds an
# optimisation on top, so the position is found numerically. The reduction is by
# faces: a bounded optimum is interior to the region or on a lower-dimensional
# face of it (an edge, an arc, a vertex), so each face is minimised with the
# point-to-target solve as the per-point evaluator and the best feasible landing
# returned. ``solve_clc`` at a point and ``solve_clc_landing`` on a line are the
# 0- and 1-dimensional cases.
# ---------------------------------------------------------------------------

def _target_frame(target):
    """Return (center, u, v) for a Target: its position and two orthonormal
    in-plane axes (N, E, V vectors).

    Convention: with ``orientation = dip = 0`` the target plane is horizontal,
    ``u`` = North and ``v`` = East. ``dip`` (degrees) tilts the plane about ``u``
    (the North axis); ``orientation`` (degrees) rotates ``u``/``v`` about the
    vertical.
    """
    center = target.position
    if center is None:
        raise ValueError("target has no position (n/e/tvd)")

    def _rot(axis, deg):
        a = np.deg2rad(deg)
        c, s = np.cos(a), np.sin(a)
        x, y, z = axis
        return np.array([
            [c + x * x * (1 - c), x * y * (1 - c) - z * s, x * z * (1 - c) + y * s],
            [y * x * (1 - c) + z * s, c + y * y * (1 - c), y * z * (1 - c) - x * s],
            [z * x * (1 - c) - y * s, z * y * (1 - c) + x * s, c + z * z * (1 - c)],
        ])

    R = _rot((0.0, 0.0, 1.0), target.orientation) @ _rot((1.0, 0.0, 0.0), target.dip)
    return center, R @ np.array([1.0, 0.0, 0.0]), R @ np.array([0.0, 1.0, 0.0])


# The measured-depth surface MD(landing point) has a smooth unit gradient in the
# feasible interior (verified: |grad MD| = 1, eikonal-like) but is punctured by
# infeasible pockets. Because _clc_solutions is vectorised (one companion-
# eigenvalue solve over N pose-pairs), a whole grid is evaluated in ONE call, so
# each face is minimised by successive BATCHED grid refinement (_refine_batched)
# rather than a sequential optimiser: infeasible evals are clamped to _BIG so the
# refinement steps around the pockets. Fully vectorised end to end.
_BIG = 1e9


def _refine_batched(fn_batch, lo, hi, stages):
    """Minimum of a batched objective ``fn_batch((M, d)) -> (M,)`` over the box
    ``[lo, hi]``, by successive batched grid refinement: each stage evaluates its
    whole grid in ONE call, then shrinks the box to the neighbouring cell of the
    best point. Fully vectorised — no sequential optimiser (an optimiser's steps
    depend on the previous one and cannot batch; here the cheap batched evals make
    one unnecessary). ``stages`` is the per-stage grid size along each axis, e.g.
    ``(41, 9)`` for a 1-D face or ``(9, 9, 9)`` for a surface. Returns
    ``(value, argmin)`` (``argmin`` an ndarray) or ``(inf, None)`` if all
    infeasible.
    """
    lo = np.asarray(lo, float).astype(float).copy()
    hi = np.asarray(hi, float).astype(float).copy()
    d = len(lo)
    best = (np.inf, None)
    for n in stages:
        axes = [np.linspace(lo[k], hi[k], n) for k in range(d)]  # grid-lint: ok staged refinement
        grid = np.stack(np.meshgrid(*axes, indexing="ij"), axis=-1).reshape(-1, d)
        vals = np.asarray(fn_batch(grid))
        i = int(np.argmin(vals))
        if not np.isfinite(vals[i]):
            return best
        best = (float(vals[i]), grid[i])
        idx = np.unravel_index(i, tuple(n for _ in range(d)))
        for k in range(d):
            lo[k] = axes[k][max(idx[k] - 1, 0)]
            hi[k] = axes[k][min(idx[k] + 1, n - 1)]
    return best


def _sphere_dir(angles):
    """Unit direction for spherical angles ``(theta, phi)``."""
    th, ph = angles
    return np.array([np.sin(th) * np.cos(ph), np.sin(th) * np.sin(ph), np.cos(th)])


def _sphere_dirs(angles):
    """Vectorised :func:`_sphere_dir`: ``(M, 2)`` angles -> ``(M, 3)`` directions."""
    th, ph = angles[:, 0], angles[:, 1]
    return np.stack([np.sin(th) * np.cos(ph),
                     np.sin(th) * np.sin(ph), np.cos(th)], axis=1)


def _point_in_polygon(a, b, verts):
    """Ray-cast test: is in-plane point ``(a, b)`` inside polygon ``verts`` (N,2)."""
    inside = False
    n = len(verts)
    j = n - 1
    for i in range(n):
        xi, yi = verts[i]
        xj, yj = verts[j]
        if ((yi > b) != (yj > b)) and (a < (xj - xi) * (b - yi) / (yj - yi) + xi):
            inside = not inside
        j = i
    return inside


_PLANAR = ("rectangle", "circle", "ellipse", "polygon")
_VOLUME = ("cube", "sphere", "gaussian")


def solve_clc_landing_region(p1, t1, t4, target, R1, R2=None, k=1.0):
    """Minimum-MD CLC landing into a target REGION, final tangent ``t4`` fixed.

    Finds the shortest measured-depth curve-hold-curve path from ``(p1, t1)`` that
    reaches any point of ``target`` while arriving with tangent ``t4``. The
    landing position is free within the region; the final tangent is given (a
    region has no single direction to couple it to).

    Parameters
    ----------
    p1, t1 : (3,) array_like
        Kickoff position and unit tangent (N, E, V).
    t4 : (3,) array_like
        Final unit tangent at the landing (fixed).
    target : welleng.target.Target
        The landing region. Supported shapes:

        * planar (in the target plane, from position + ``orientation``/``dip``):
          ``point``, ``rectangle`` (``pos1``/``pos2``), ``circle`` (``radius``),
          ``ellipse`` (``radius_1``/``radius_2``), ``polygon`` (``vertices``);
        * volumetric (in NEV): ``cube`` (``half_extents``), ``sphere``
          (``radius``), ``gaussian`` (the Mahalanobis ellipsoid of ``cov`` at
          radius ``k``).
    R1, R2 : float
        Arc radii; ``R2`` defaults to ``R1``.
    k : float
        Mahalanobis radius for a ``gaussian`` target (default 1 = the 1-sigma
        ellipsoid); ignored for other shapes.

    Returns
    -------
    dict or None
        The shortest landing: ``beta``, ``alpha1``, ``alpha2``, ``total_md``
        (as :func:`solve_clc`) plus ``p4`` (the solved landing point, NEV); for a
        planar target also ``ab`` (its in-plane coordinates). ``None`` if no point
        of the region is reachable with a feasible CLC.

    Notes
    -----
    Feasible here means both doglegs are <= pi (error-modellable). This is
    STRICTER than :func:`solve_clc`, which also returns paths that loop the long
    way (a dogleg > pi), so a caller moving from ``solve_clc`` to the region API
    may see some solutions disappear. Landing on a LINE with the exit tangent
    along that line is a different problem — use :func:`solve_clc_landing`, not a
    ``line`` shape here (the region API takes ``t4`` as an independent fixed
    tangent).
    """
    R2 = R1 if R2 is None else R2
    t4 = np.asarray(t4, float)
    center = target.position
    g = target.geometry
    shape = target.shape

    def _md(p4):
        s = solve_clc(p1, t1, np.asarray(p4, float), t4, R1, R2)
        if s is None or s["alpha1"] > np.pi + 1e-9 or s["alpha2"] > np.pi + 1e-9:
            return np.inf, None
        return s["total_md"], s

    def mdb(pts):
        """Batched measured depth: ``(N, 3)`` points -> ``(N,)`` min feasible MD
        (``inf`` where infeasible), in ONE vectorised ``_clc_solutions`` call. The
        general degree-10 form may miss a degenerate (planar) pose; the scalar
        polish (``mdf``) resolves the final point exactly, so this is used only to
        locate the seed grid."""
        pts = np.atleast_2d(np.asarray(pts, float))
        n = len(pts)
        _, a1, a2, md, valid = _clc_solutions(
            [p1] * n, [t1] * n, list(pts), [t4] * n, R1, R2)
        a1, a2, md, valid = map(np.asarray, (a1, a2, md, valid))
        feas = valid & (a1 <= np.pi + 1e-9) & (a2 <= np.pi + 1e-9)
        return np.where(feas, md, np.inf).min(axis=1)

    if shape == "point":
        _, s = _md(center)
        return None if s is None else {**s, "p4": center, "ab": (0.0, 0.0)}

    cands = []          # (md, p4)
    frame = None
    # every face is minimised by fully-vectorised batched grid refinement — one
    # _clc_solutions call per stage, no sequential optimiser. Stages are chosen
    # so the refinement reaches sub-cm on these scales.
    PLANAR_ST = (9, 9, 7, 7)          # a 2-D face (box / disk interior)
    CURVE_ST = (49, 9, 9)             # a 1-D curved edge (circle/ellipse boundary)
    SEG_ST = (17, 9, 9)              # a 1-D straight segment (polygon edge)
    SURF_ST = (13, 9, 9, 7)          # a 2-D curved surface (sphere / ellipsoid)
    VOL_ST = (9, 7, 7, 5)            # a 3-D interior
    if shape in _PLANAR:
        c, u, v = frame = _target_frame(target)

        def Pv(A):                             # vectorised: (M, 2) -> (M, 3)
            """In-plane ``(a, b)`` offsets to NEV points on the target plane."""
            A = np.atleast_2d(A)
            return c + A[:, 0:1] * u + A[:, 1:2] * v

        def p4_of(ab):
            """One in-plane ``(a, b)`` offset to its NEV point."""
            return Pv(np.asarray(ab, float)[None])[0]

        if shape == "rectangle":
            (a0, b0), (a1, b1) = g["pos1"], g["pos2"]
            lo = (min(a0, a1), min(b0, b1))
            hi = (max(a0, a1), max(b0, b1))
            val, ab = _refine_batched(lambda A: mdb(Pv(A)), lo, hi, PLANAR_ST)
            if ab is not None:
                cands.append((val, p4_of(ab)))
        elif shape == "circle":
            r = float(g["radius"])
            val, ab = _refine_batched(
                lambda A: np.where(A[:, 0] ** 2 + A[:, 1] ** 2 <= r * r,
                                   mdb(Pv(A)), _BIG),
                (-r, -r), (r, r), PLANAR_ST)
            if ab is not None and ab[0] ** 2 + ab[1] ** 2 <= r * r + 1e-6:
                cands.append((val, p4_of(ab)))
            vb, s = _refine_batched(
                lambda A: mdb(Pv(np.stack(
                    [r * np.cos(A[:, 0]), r * np.sin(A[:, 0])], axis=1))),
                [0.0], [2 * np.pi], CURVE_ST)
            if s is not None:
                cands.append((vb, p4_of((r * np.cos(s[0]), r * np.sin(s[0])))))
        elif shape == "ellipse":
            r1, r2 = float(g["radius_1"]), float(g["radius_2"])
            val, ab = _refine_batched(
                lambda A: np.where((A[:, 0] / r1) ** 2 + (A[:, 1] / r2) ** 2 <= 1.0,
                                   mdb(Pv(A)), _BIG),
                (-r1, -r2), (r1, r2), PLANAR_ST)
            if ab is not None and (ab[0] / r1) ** 2 + (ab[1] / r2) ** 2 <= 1.0 + 1e-6:
                cands.append((val, p4_of(ab)))
            vb, s = _refine_batched(
                lambda A: mdb(Pv(np.stack(
                    [r1 * np.cos(A[:, 0]), r2 * np.sin(A[:, 0])], axis=1))),
                [0.0], [2 * np.pi], CURVE_ST)
            if s is not None:
                cands.append((vb, p4_of((r1 * np.cos(s[0]), r2 * np.sin(s[0])))))
        elif shape == "polygon":
            verts = np.asarray(g["vertices"], float)
            lo, hi = verts.min(0), verts.max(0)

            def _in_poly_batch(A):
                return np.array([_point_in_polygon(a, b, verts) for a, b in A])
            val, ab = _refine_batched(
                lambda A: np.where(_in_poly_batch(A), mdb(Pv(A)), _BIG),
                lo, hi, PLANAR_ST)
            if ab is not None and _point_in_polygon(ab[0], ab[1], verts):
                cands.append((val, p4_of(ab)))
            for i in range(len(verts)):
                p, q = verts[i], verts[(i + 1) % len(verts)]
                vb, s = _refine_batched(
                    lambda A, p=p, q=q: mdb(Pv(p[None, :] + A[:, 0:1] * (q - p)[None, :])),
                    [0.0], [1.0], SEG_ST)
                if s is not None:
                    cands.append((vb, p4_of(p + s[0] * (q - p))))
    elif shape == "cube":
        h = np.asarray(g["half_extents"], float)
        val, x = _refine_batched(mdb, center - h, center + h, VOL_ST)  # spans faces
        if x is not None:
            cands.append((val, x))
    elif shape == "sphere":
        r = float(g["radius"])
        val, x = _refine_batched(
            lambda A: np.where(np.sum((A - center) ** 2, axis=1) <= r * r,
                               mdb(A), _BIG),
            center - r, center + r, VOL_ST)
        if x is not None and np.sum((x - center) ** 2) <= r * r + 1e-6:
            cands.append((val, x))
        vb, a = _refine_batched(lambda A: mdb(center + r * _sphere_dirs(A)),
                                [0.0, 0.0], [np.pi, 2 * np.pi], SURF_ST)
        if a is not None:
            cands.append((vb, center + r * _sphere_dir(a)))
    elif shape == "gaussian":
        if target.cov is None:
            raise ValueError("a gaussian target needs a covariance (cov)")
        L = np.linalg.cholesky(target.cov)
        Li = np.linalg.inv(L)
        ext = k * np.sqrt(np.diag(target.cov))

        def maha_b(A):
            """Squared Mahalanobis distance of each NEV point from the centre."""
            D = (np.atleast_2d(A) - center) @ Li.T
            return np.sum(D * D, axis=1)
        val, x = _refine_batched(
            lambda A: np.where(maha_b(A) <= k * k, mdb(A), _BIG),
            center - ext, center + ext, VOL_ST)
        if x is not None and maha_b(x)[0] <= k * k + 1e-6:
            cands.append((val, x))
        vb, a = _refine_batched(
            lambda A: mdb(center + k * (_sphere_dirs(A) @ L.T)),
            [0.0, 0.0], [np.pi, 2 * np.pi], SURF_ST)
        if a is not None:
            cands.append((vb, center + k * (L @ _sphere_dir(a))))
    else:
        raise NotImplementedError(
            f"landing into a {shape!r} target is not implemented (supported: "
            "point, rectangle, circle, ellipse, polygon, cube, sphere, gaussian)"
        )

    cands = [c for c in cands if c[1] is not None and np.isfinite(c[0])]
    if not cands:
        return None
    # candidates were ranked by the BATCHED mdb; re-solve each (shortest first)
    # with the scalar solve_clc, which is authoritative and handles the degenerate
    # planar pose the general degree-10 form can miss. Return the shortest that is
    # genuinely feasible; None if none are (never crash on a None re-solve).
    for _, p4c in sorted(cands, key=lambda c: c[0]):
        p4 = np.asarray(p4c, float)
        _, s = _md(p4)
        if s is None:
            continue
        out = {**s, "p4": p4}
        if frame is not None:
            c, u, v = frame
            out["ab"] = (float((p4 - c) @ u), float((p4 - c) @ v))
        return out
    return None


