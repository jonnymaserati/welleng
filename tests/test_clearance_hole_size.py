"""The hole in the Mahalanobis separation factor.

The factor is the least scaled distance to any point of a sphere, of the two
radii plus the surface margin, about the offset's centre. References: the
nearest point of the sphere found by bisection at 40 digits (values below), and
by a general constrained minimiser that knows nothing of the method.
"""
import numpy as np
import pytest
from scipy import optimize

from welleng.clearance import IscwsaClearance, MahalanobisClearance
from welleng.survey import Survey, SurveyHeader

K, SM, INCH = 3.5, 0.3, 0.0254
LONG = np.diag([100.25, 1.25, 1.25])
SKEW = np.array([[9.25, 3.0, -1.0], [3.0, 4.25, 0.5], [-1.0, 0.5, 2.25]])


def _well(east, radius=0.1, cov=None):
    md = np.arange(0.0, 91.0, 30.0)  # grid-lint: ok survey stations
    cov = np.eye(3) if cov is None else cov
    return Survey(
        md=md, inc=np.zeros(4), azi=np.zeros(4), radius=radius,
        start_nev=[0.0, east, 0.0], start_xyz=[east, 0.0, 0.0],
        cov_nev=np.tile(cov, (4, 1, 1)), header=SurveyHeader(azi_reference="grid"))


@pytest.fixture(scope="module")
def kernel():
    """A clearance without the project-ahead floor, for its factor alone."""
    return MahalanobisClearance(_well(0.0), _well(20.0), k=K, Sm=SM, sigma_pa=0.0)


@pytest.mark.parametrize("cov, d, holes, factor", [
    (LONG, (24.896, 3.812, 0.0), (36.0, 24.0), 0.998086),
    (LONG, (24.847, 3.368, 0.0), (12.25, 12.25), 0.998840),
    (LONG, (24.836, 3.275, 0.0), (8.5, 8.5), 0.999132),
    (LONG, (30.0, 0.0, 0.0), (36.0, 24.0), 0.825768),    # along an axis
    (SKEW, (6.0, 5.0, -4.0), (36.0, 24.0), 0.933135),
    (SKEW, (0.5, 0.5, 0.0), (36.0, 24.0), 0.0),          # holes overlap
])
def test_against_the_nearest_point_at_40_digits(kernel, cov, d, holes, factor):
    rr, ro = (0.5 * INCH * h for h in holes)
    got = kernel._sf_point(
        np.zeros(3), 0.4 * cov, rr, np.array(d), 0.6 * cov, ro)
    assert got == pytest.approx(factor, abs=1e-6)


def _random_cases(n=300):
    rng = np.random.default_rng(3)
    axes = np.linalg.qr(rng.normal(size=(n, 3, 3)))[0]
    lam = 10.0 ** rng.uniform(-1.0, 2.0, (n, 3))
    S = np.einsum("nij,nj,nkj->nik", axes, lam, axes)
    R = rng.uniform(0.3, 3.0, n)
    d = rng.normal(size=(n, 3))
    d *= (R * (1.0 + 10.0 ** rng.uniform(-1.0, 1.5, n))
          / np.linalg.norm(d, axis=1))[:, None]
    return 0.5 * (S + S.transpose(0, 2, 1)), d, R


def test_against_a_general_minimiser(kernel):
    S, d, R = _random_cases()
    got = kernel._hole_distance(S, d, R)
    for n in range(len(d)):
        inv = np.linalg.inv(S[n])
        res = optimize.minimize(
            lambda b: (d[n] - b) @ inv @ (d[n] - b), np.zeros(3),
            jac=lambda b: -2.0 * inv @ (d[n] - b), method="SLSQP",
            constraints=dict(type="ineq", fun=lambda b: R[n] ** 2 - b @ b,
                             jac=lambda b: -2.0 * b),
            options=dict(ftol=1e-14, maxiter=500))
        assert got[n] == pytest.approx(np.sqrt(res.fun), rel=1e-5)


def test_between_the_pedal_rule_and_the_radii_taken_off_the_centre_line(kernel):
    S, d, R = _random_cases()
    D = np.linalg.norm(d, axis=1)
    got = kernel._hole_distance(S, d, R)
    pedal = (D - R) / np.sqrt(np.einsum("ni,nij,nj->n", d, S, d) / D ** 2)
    line = (D - R) / D * np.sqrt(
        np.einsum("ni,nij,nj->n", d, np.linalg.inv(S), d))
    assert np.all(got >= pedal * (1.0 - 1e-9))
    assert np.all(got <= line * (1.0 + 1e-9))
    assert np.max(line / got) > 1.05       # the two are not the same thing


def test_one_point_and_a_row_of_points_agree(kernel):
    S, d, R = _random_cases(40)
    row = kernel._sf_row(np.zeros(3), np.zeros((3, 3)), 0.0, d, S, R)
    one = [kernel._sf_point(np.zeros(3), np.zeros((3, 3)), 0.0, *x)
           for x in zip(d, S, R)]
    np.testing.assert_allclose(row, one, rtol=1e-12)


def test_a_direction_without_variance(kernel):
    """Apart by more than the radii in a perfectly known direction: clear. By
    less: the hole is reached at that offset, where it is narrower."""
    S = np.tile(np.diag([1.0, 1.0, 0.0]), (3, 1, 1))
    d = np.array([[5.0, 0.0, 0.6], [5.0, 0.0, 1.1], [0.0, 0.0, 2.0]])
    got = kernel._hole_distance(S, d, np.ones(3))
    assert got[0] == pytest.approx(5.0 - 0.8, rel=1e-9)
    assert np.all(np.isinf(got[1:]))
    # no variance at all
    assert np.isinf(kernel._hole_distance(np.zeros((1, 3, 3)), d[:1], np.ones(1))[0])


def test_no_hole_is_the_distance_to_the_centre(kernel):
    S, d, _ = _random_cases(40)
    want = np.sqrt(np.einsum("ni,nij,nj->n", d, np.linalg.inv(S), d))
    np.testing.assert_allclose(
        kernel._hole_distance(S, d, np.zeros(40)), want, rtol=1e-9)


def test_a_clearance_measures_to_the_rim_of_the_hole():
    """Two parallel vertical wells, the uncertainty long at 30 degrees to the
    line between them: every station has the same factor."""
    c, s = np.cos(np.radians(30.0)), np.sin(np.radians(30.0))
    turn = np.array([[c, -s, 0.0], [s, c, 0.0], [0.0, 0.0, 1.0]])
    cov = 0.5 * turn @ np.diag([1.0, 25.0, 1.0]) @ turn.T
    result = MahalanobisClearance(
        _well(0.0, 0.45, cov), _well(8.0, 0.30, cov), k=K, Sm=SM, sigma_pa=0.5)
    angle = np.linspace(0.0, 2.0 * np.pi, 20001)  # grid-lint: ok points of a circle
    rim = np.array([[0.0], [8.0]]) - 1.05 * np.array([np.cos(angle), np.sin(angle)])
    inv = np.linalg.inv(2.0 * cov[:2, :2] + 0.25 * np.eye(2))
    want = np.sqrt(np.einsum("in,ij,jn->n", rim, inv, rim).min()) / K
    assert result.min_sf == pytest.approx(want, rel=1e-6)


def _curved(md, inc, azi, start):
    return Survey(
        md=md, inc=inc, azi=azi, start_nev=start,
        start_xyz=[start[1], start[0], start[2]], radius=0.10795,
        header=SurveyHeader(
            latitude=60.0, b_total=50000.0, dip=70.0, declination=0.0,
            convergence=0.0, azi_reference="grid", G=9.80665),
        error_model="ISCWSA MWD Rev4")


def test_a_dip_beside_a_station_is_found():
    """The separation rule's least factor lies 15 m past a station of a 300 m
    leg, before the first point sampled in it, and the leg has another, higher
    dip. The reference is the same pair with a station put at the dip."""
    md = np.array([0.0, 600, 900, 1200, 1500, 1800, 2100, 2400, 2700, 3000])
    inc = np.interp(md, [0, 600, 1500, 3000], [0, 0, 75, 75])
    azi = np.full(md.size, 10.0)
    md_o = np.array([0.0, 600, 900, 1200, 1500, 1800, 2100, 2400, 2700, 3000,
                     3300, 3600])
    inc_o = np.interp(md_o, [0, 600, 1500, 2700, 3600], [0, 0, 45, 80, 80])
    azi_o = np.interp(md_o, [0, 1500, 2700, 3600], [200, 200, 320, 320])
    offset = _curved(md_o, inc_o, azi_o, [1190.2994, 1512.9420, -711.3121])
    args = dict(k=K, Sm=SM, sigma_pa=0.5)
    got = np.nanmin(IscwsaClearance(
        _curved(md, inc, azi, [0.0, 0.0, 0.0]), offset, **args).sf)
    at = np.searchsorted(md, 2114.758)
    split = _curved(np.insert(md, at, 2114.758), np.insert(inc, at, 75.0),
                    np.insert(azi, at, 10.0), [0.0, 0.0, 0.0])
    want = np.nanmin(IscwsaClearance(split, offset, minimize_sf=False, **args).sf)
    assert want < 2.92
    assert got <= want + 1e-5


def test_a_minimum_on_each_side_of_a_station():
    """Two wells close together over the offset's second station: the factor has
    a minimum in the leg on each side of it, 3.237 and 3.240. The lower one is
    not in the pair of legs with the lowest estimate."""
    def well(md, inc, azi, start, first, growth):
        first = np.array(first)
        return Survey(
            md=md, inc=inc, azi=azi, start_nev=start,
            start_xyz=[start[1], start[0], start[2]], radius=0.4,
            cov_nev=np.array(growth)[:, None, None] * first,
            header=SurveyHeader(azi_reference="grid"))

    result = MahalanobisClearance(
        well([0.0, 559.797, 897.812], [90.0, 100.202, 110.403],
             [199.536, 203.949, 208.363], [0.0, 0.0, 2000.0],
             [[0.0482, -0.0900, -0.0743], [-0.0900, 0.6181, 0.4823],
              [-0.0743, 0.4823, 0.4328]], [1.0, 6.682, 12.545]),
        well([0.0, 139.459, 418.743, 536.448], [90.0, 90.0, 21.29, 21.29],
             [199.536, 199.536, 244.414, 244.414], [5.855, -5.586, 2008.127],
             [[0.4768, 0.1871, 0.4124], [0.1871, 0.1130, 0.1618],
              [0.4124, 0.1618, 0.5250]], [1.0, 2.25, 6.255, 8.543]),
        k=K, Sm=SM, sigma_pa=0.5)
    a, b = (result._at(result._curve(w), q)
            for w, q in ((result.ref, 132.8), (result.offset, 129.4)))
    there = result._sf_point(*a, *b)
    assert there < 3.2385
    assert result.min_sf <= there
