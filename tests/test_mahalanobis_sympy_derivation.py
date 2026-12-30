"""Symbolic proofs behind ``MahalanobisClearance``.

1. ``_quad_form_inv``: the linear-solve path ``d' S^-1 d`` and the eigen path
   ``sum_i (v_i' d)^2 / lambda_i`` are the same quantity, because
   ``S = V diag(lambda) V'`` with ``V`` orthogonal gives
   ``S^-1 = V diag(1/lambda) V'``. Proved for a general rotation (Euler-Rodrigues
   from an unnormalised quaternion) and general positive eigenvalues.

2. Mahalanobis separation factor >= pedal (ISCWSA) separation factor, with the
   same floored covariance ``S = C_ref + C_off + sigma_pa^2 I`` in both. With
   ``dp = (D - R) u`` for unit ``u`` the two are
   ``(D - R) sqrt(u' S^-1 u) / k`` and ``(D - R) / (k sqrt(u' S u))``, so the
   claim is ``(u' S u)(u' S^-1 u) >= 1``. In S's eigenbasis, with ``w`` the
   components of ``u``:
   ``(sum l_i w_i^2)(sum w_i^2 / l_i) - (sum w_i^2)^2
   = sum_{i<j} w_i^2 w_j^2 (l_i - l_j)^2 / (l_i l_j) >= 0`` -- equality only
   when ``u`` lies in one eigenspace (a spherical ellipsoid, where the two
   rules coincide). That is the factor without holes. With them, the pedal
   factor is 3's ``(v'd - R) / sqrt(v'Sv)`` at ``v = u``, and its greatest
   value over ``v`` is the Mahalanobis one, so the order is the same.

3. The hole (``_hole_distance``): with ``b = (I + mu S)^-1 d`` the least
   distance to the sphere ``|b| = R`` meets the first-order condition
   ``S^-1 (d - b) = mu b``, and ``sqrt((d-b)' S^-1 (d-b))`` equals
   ``(v'd - R) / sqrt(v'Sv)`` with ``v = b/|b|``, at which that is stationary
   in ``v``. The problem is convex, so the point is the minimum.

4. ``1/|b|`` is concave in ``mu``, so Newton's method on it climbs to the root
   from below: its second derivative is
   ``-3 (s0 s2 - s1^2) / s0^(5/2)``, ``s_n = sum b_i^2 (l_i/(1 + mu l_i))^n``,
   and ``s0 s2 - s1^2`` is a sum of squares.
"""
import itertools

import sympy as sp


def test_solve_and_eigen_quadratic_forms_are_identical():
    a, b, c, e = sp.symbols("a b c e", real=True)
    n2 = a ** 2 + b ** 2 + c ** 2 + e ** 2
    # rotation from an unnormalised quaternion (a, b, c, e): orthogonal for any
    # non-zero quaternion
    V = sp.Matrix([
        [a*a + b*b - c*c - e*e, 2*(b*c - a*e), 2*(b*e + a*c)],
        [2*(b*c + a*e), a*a - b*b + c*c - e*e, 2*(c*e - a*b)],
        [2*(b*e - a*c), 2*(c*e + a*b), a*a - b*b - c*c + e*e],
    ]) / n2
    assert sp.simplify(V.T * V - sp.eye(3)) == sp.zeros(3)
    lam = sp.symbols("l1:4", positive=True)
    d = sp.Matrix(sp.symbols("d1:4", real=True))
    S = V * sp.diag(*lam) * V.T
    S_inv_eig = V * sp.diag(*[1 / x for x in lam]) * V.T
    assert sp.simplify(S * S_inv_eig - sp.eye(3)) == sp.zeros(3)
    proj = V.T * d
    eig_form = sum(proj[i] ** 2 / lam[i] for i in range(3))
    assert sp.simplify((d.T * S_inv_eig * d)[0] - eig_form) == 0


def test_mahalanobis_is_never_below_pedal():
    lam = sp.symbols("l1:4", positive=True)
    w = sp.symbols("w1:4", real=True)
    lhs = (sum(li * x ** 2 for li, x in zip(lam, w))
           * sum(x ** 2 / li for li, x in zip(lam, w))
           - sum(x ** 2 for x in w) ** 2)
    rhs = sum(w[i] ** 2 * w[j] ** 2 * (lam[i] - lam[j]) ** 2 / (lam[i] * lam[j])
              for i, j in itertools.combinations(range(3), 2))
    assert sp.simplify(lhs - rhs) == 0
    # every term of rhs is a square over a positive product: rhs >= 0, and with
    # |u| = 1 (sum w^2 = 1) this is (u'Su)(u'S^-1u) >= 1.


def test_the_nearest_point_of_the_hole():
    lam = sp.symbols("l1:4", positive=True)
    d = sp.symbols("d1:4", real=True)
    mu = sp.symbols("mu", positive=True)
    b = [x / (1 + mu * li) for x, li in zip(d, lam)]
    for x, bi, li in zip(d, b, lam):
        assert sp.simplify((x - bi) / li - mu * bi) == 0
    R2 = sum(bi ** 2 for bi in b)                       # |b| = R
    bSb = sum(li * bi ** 2 for bi, li in zip(b, lam))
    least2 = sum((x - bi) ** 2 / li for x, bi, li in zip(d, b, lam))
    plane = (sum(bi * x for bi, x in zip(b, d)) - R2) / sp.sqrt(bSb)
    assert sp.simplify(least2 - mu ** 2 * bSb) == 0
    assert sp.simplify(plane ** 2 - least2) == 0
    # stationary in v: with g(v) = (v'd - R|v|) / sqrt(v'Sv), which does not
    # change with the length of v, the gradient at v = b is zero
    for x, bi, li in zip(d, b, lam):
        grad = (x - bi) * bSb - sum(
            bj * (y - bj) for bj, y in zip(b, d)) * li * bi
        assert sp.simplify(grad) == 0


def test_the_inverse_length_of_b_is_concave():
    lam = sp.symbols("l1:4", positive=True)
    d = sp.symbols("d1:4", positive=True)
    mu = sp.symbols("mu", positive=True)
    b = [x / (1 + mu * li) for x, li in zip(d, lam)]
    c = [li / (1 + mu * li) for li in lam]
    s0, s1, s2 = (sum(bi ** 2 * ci ** n for bi, ci in zip(b, c)) for n in range(3))
    second = sp.diff(1 / sp.sqrt(s0), mu, 2) * s0 ** sp.Rational(5, 2)
    assert sp.simplify(second + 3 * (s0 * s2 - s1 ** 2)) == 0
    squares = sum((b[i] * b[j] * (c[i] - c[j])) ** 2
                  for i, j in itertools.combinations(range(3), 2))
    assert sp.simplify(s0 * s2 - s1 ** 2 - squares) == 0


def test_pedal_equals_mahalanobis_for_a_spherical_ellipsoid():
    lam, D, R, k = sp.symbols("lam D R k", positive=True)
    w = sp.symbols("w1:4", real=True)
    unit = {w[2]: sp.sqrt(1 - w[0] ** 2 - w[1] ** 2)}
    maha = (D - R) * sp.sqrt(sum(x ** 2 / lam for x in w)) / k
    pedal = (D - R) / (k * sp.sqrt(sum(lam * x ** 2 for x in w)))
    assert sp.simplify((maha - pedal).subs(unit)) == 0
