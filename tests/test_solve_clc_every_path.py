"""solve_clc returns every path, and each path ends at the target.

The expected paths are laid out by hand from their turns and hold, or found by
a Newton solve from many starts that uses none of the equations of
SPE-204111-PA.
"""
import numpy as np
import pytest

from welleng.connector import Connector
from welleng.sawaryn_analytical import solve_clc, solve_clc_2d, tangent

START = np.zeros(3)
X, Y, Z = np.eye(3)

# p4, t1, t4, R1, R2, then hold, turns in degrees, length
POSE_A = (np.array([-1000.0, -1300.0, 0.0]), X, Y, 1000.0, 1300.0)
PATHS_A = [
    (300.0, 0.0, 270.0, 6426.1057),
    (3238.8269, 219.70801, 230.29199, 12298.6146),
    (300.0, 255.13718, 345.13718, 12583.8982),
    (2300.0, 270.0, 270.0, 13138.4947),         # leaves the plane, either side
]
POSE_B = (np.array([1000.0, 0.0, -1000.0]), Z, Z, 1000.0, 1000.0)
PATHS_B = [
    (1000.0, 180.0, 180.0, 7283.1853),
    (1414.2136, 135.0, 225.0, 7697.3989),
    (1414.2136, 225.0, 135.0, 7697.3989),
    (2449.4897, 290.79657, 290.79657, 12600.2050),
]
POSES = [(POSE_A, PATHS_A), (POSE_B, PATHS_B)]


def _arc_end(frm, to, turn, R):
    """End of an arc from one direction to another through ``turn``."""
    if turn == 0.0:
        return np.zeros(3)
    u = (to - np.cos(turn) * frm) / np.sin(turn)
    return R * (np.sin(turn) * frm + (1 - np.cos(turn)) * u)


def _miss(s, p4, t1, t4, R1, R2):
    """Distance from the target to the end of a path, without tan(alpha/2)."""
    h = s["hold_vec"]
    a1, a2 = s["alpha1"], s["alpha2"]
    if np.pi in (a1, a2):
        # the plane of a half turn is free: its diameter must fill the gap
        flat = _arc_end(t1, h, a1, R1) if a1 != np.pi else 0.0
        flat = flat + (_arc_end(h, t4, a2, R2) if a2 != np.pi else 0.0)
        gap = np.linalg.norm(p4 - flat - s["beta"] * h)
        d1, d2 = 2 * R1 * (a1 == np.pi), 2 * R2 * (a2 == np.pi)
        return max(abs(d1 - d2) - gap, gap - d1 - d2, 0.0)
    for a, t in ((a1, t1), (a2, t4)):
        assert h @ t == pytest.approx(np.cos(a), abs=1e-9)
    end = _arc_end(t1, h, a1, R1) + s["beta"] * h + _arc_end(h, t4, a2, R2)
    return np.linalg.norm(end - p4)


def _assert_paths(sols, want, scale=1.0):
    assert len(sols) == len(want)
    got = sorted((round(s["beta"], 4), s["alpha1"], s["alpha2"], s["total_md"])
                 for s in sols)
    for g, w in zip(got, sorted(want)):
        assert g[0] == pytest.approx(w[0] * scale, abs=1e-3)
        np.testing.assert_allclose(np.degrees(g[1:3]), w[1:3], atol=1e-3)
        assert g[3] == pytest.approx(w[3] * scale, abs=1e-3)


@pytest.mark.parametrize("solve", [solve_clc, solve_clc_2d])
@pytest.mark.parametrize("pose, want", POSES)
def test_every_path_of_a_flat_and_of_a_parallel_pair(solve, pose, want):
    p4, t1, t4, R1, R2 = pose
    sols = solve(START, t1, p4, t4, R1, R2, return_all=True)
    _assert_paths(sols, want)
    assert max(_miss(s, *pose) for s in sols) < 1e-6
    assert solve(START, t1, p4, t4, R1, R2)["total_md"] == pytest.approx(
        min(w[3] for w in want), abs=1e-3)


@pytest.mark.parametrize("pose, want", POSES)
def test_the_paths_do_not_depend_on_the_frame_the_unit_or_the_sense(pose, want):
    p4, t1, t4, R1, R2 = pose
    q, _ = np.linalg.qr(np.random.default_rng(2).normal(size=(3, 3)))
    shift = np.array([512.0, -77.0, 2100.0])
    _assert_paths(solve_clc(shift, q @ t1, shift + q @ p4, q @ t4, R1, R2,
                            return_all=True), want)
    k = 0.3048
    _assert_paths(solve_clc(START, t1, k * p4, t4, k * R1, k * R2, return_all=True),
                  want, scale=k)
    back = [(b, a2, a1, md) for b, a1, a2, md in want]
    _assert_paths(solve_clc(p4, -t4, START, -t1, R2, R1, return_all=True), back)


@pytest.mark.parametrize("dR", [-1e-9, 1e-9])
def test_a_radius_a_rounding_error_away_keeps_the_shortest_path(dR):
    p4, t1, t4, R1, R2 = POSE_A
    s = solve_clc(START, t1, p4, t4, R1, R2 + dR)
    assert s["total_md"] == pytest.approx(6426.1057, abs=1e-3)


def test_one_half_turn_beside_an_ordinary_turn():
    """Hold 700, turns 180 and 90 degrees, in space."""
    pose = (np.array([1300.0, 2000.0, -2000.0]), Z, X, 1000.0, 1300.0)
    p4, t1, t4, R1, R2 = pose
    s = solve_clc(START, t1, p4, t4, R1, R2)
    assert (s["beta"], s["alpha1"], s["alpha2"]) == pytest.approx(
        (700.0, np.pi, np.pi / 2))
    assert s["total_md"] == pytest.approx(5883.628, abs=1e-3)
    back = solve_clc(p4, -t4, START, -t1, R2, R1)
    assert back["total_md"] == pytest.approx(5883.628, abs=1e-3)


@pytest.mark.parametrize("pose, length", [(POSE_A, 6426.1057), (POSE_B, 7697.3989)])
def test_the_connector_takes_the_shortest_path_it_can_draw(pose, length):
    """Two half turns are shorter on the second pose, and have no
    minimum-curvature stations."""
    p4, t1, t4, R1, R2 = pose
    with pytest.warns(UserWarning, match="long way"):
        c = Connector(pos1=START, vec1=t1, pos2=p4, vec2=t4,
                      dls_design=np.degrees(30 / R1), dls_design2=np.degrees(30 / R2))
    assert c.md_target == pytest.approx(length, abs=1e-3)
    end = (c.pos3 + _arc_end(c.vec3, t4, c.dogleg2, R2))
    np.testing.assert_allclose(end, p4, atol=1e-6)


# -- against a solve that knows nothing of Eq. 15 ------------------------------

def _paths_by_newton(t1, t4, p4, R1, R2, rng, n=240):
    """Every path, from many starting hold directions and holds."""
    scale = np.linalg.norm(p4) + R1 + R2
    found = []
    for s1 in (1, -1):
        for s2 in (1, -1):
            h = rng.normal(size=(n, 3))
            for base, lo in ((t1, 0), (p4 / np.linalg.norm(p4), n // 3)):
                h[lo:lo + n // 3] = base + (
                    rng.normal(size=(n // 3, 3))
                    * 10 ** rng.uniform(-4, 0, (n // 3, 1)))
            h /= np.linalg.norm(h, axis=1)[:, None]
            x = np.c_[h, rng.uniform(0, 1, n)]

            def half(h, s, t):
                return s * (np.linalg.norm(h - t, axis=1)
                            / np.linalg.norm(h + t, axis=1))[:, None]

            def gap(x):
                h, b = x[:, :3], x[:, 3:] * scale
                end = (R1 * half(h, s1, t1) * (t1 + h) + b * h
                       + R2 * half(h, s2, t4) * (h + t4))
                return np.c_[(end - p4) / scale, (h ** 2).sum(1) - 1]

            with np.errstate(all="ignore"):
                for _ in range(60):
                    J = np.stack([(gap(x + d) - gap(x - d)) / 2e-7
                                  for d in 1e-7 * np.eye(4)], axis=-1)
                    J = np.nan_to_num(J, posinf=0, neginf=0) + 1e-14 * np.eye(4)
                    dx = np.linalg.solve(J, -np.nan_to_num(gap(x))[..., None])[..., 0]
                    big = np.abs(dx).max(1)
                    x = x + dx * np.minimum(1, 0.3 / np.maximum(big, 1e-300))[:, None]
                ok = (np.abs(gap(x)).max(1) < 1e-12) & (x[:, 3] > -1e-12)
            for h, b in zip(x[ok, :3], x[ok, 3] * scale):
                a = [2 * np.arctan2(np.linalg.norm(h - t), np.linalg.norm(h + t))
                     for t in (t1, t4)]
                a = [v if s > 0 else 2 * np.pi - v for v, s in zip(a, (s1, s2))]
                if max(a) < 2 * np.pi - 1e-7 and not any(
                    abs(b - f[0]) < 1e-6 * scale and np.allclose(a, f[1:], atol=1e-5)
                    for f in found
                ):
                    found.append((b, *a))
    return found, scale


@pytest.mark.parametrize("kind", ["space", "flat", "nearly flat", "parallel",
                                  "nearly straight"])
def test_no_path_is_missed_and_every_path_reaches_the_target(kind):
    rng = np.random.default_rng(20270102)

    def unit():
        v = rng.normal(size=3)
        return v / np.linalg.norm(v)

    for n in range(40):
        t1, t4, p4 = unit(), unit(), unit() * rng.uniform(150, 3000)
        R1, R2 = rng.uniform(250, 1000, 2)
        if kind == "parallel":
            t4 = t1 if n % 2 else -t1
        elif "flat" in kind:
            c = np.cross(t1, t4) / np.linalg.norm(np.cross(t1, t4))
            p4 = p4 - (p4 @ c) * c
            if kind == "nearly flat":
                p4 = p4 + c * np.linalg.norm(p4) * 10 ** rng.uniform(-9, -3)
        elif kind == "nearly straight":
            R1 = R2 = 572.957795
            inc, azi = rng.uniform(5, 90), rng.uniform(0, 360)
            t1 = tangent(inc, azi)
            t4 = tangent(inc + rng.normal(0, 1), azi + rng.normal(0, 1))
            p4 = (t1 + t4) * rng.uniform(10, 75) + rng.normal(0, 0.3, 3)
        want, scale = _paths_by_newton(t1, t4, p4, R1, R2, rng)
        sols = solve_clc(START, t1, p4, t4, R1, R2, return_all=True)
        for b, a1, a2 in want:
            assert any(
                abs(s["beta"] - b) < 1e-5 * scale
                and abs(s["alpha1"] - a1) < 1e-3 and abs(s["alpha2"] - a2) < 1e-3
                for s in sols
            ) or sols[0]["possibly_incomplete"], (kind, n, b, a1, a2)
        for s in sols:
            assert _miss(s, p4, t1, t4, R1, R2) < 1e-6, (kind, n)



def test_round_numbers_give_the_same_paths_in_every_frame():
    """On a grid of round lengths the coefficients of the turn equations can
    vanish exactly; turned in space they vanish to rounding."""
    rng = np.random.default_rng(1)
    for _ in range(150):
        t4 = [X, Y, Z, -X, -Z][rng.integers(5)]
        p4 = rng.integers(-6, 7, 3) * 500.0
        R1, R2 = rng.choice([500.0, 1000.0, 1500.0], 2)
        if not p4.any():
            continue
        q, _ = np.linalg.qr(rng.normal(size=(3, 3)))
        sets = [
            [round(s["total_md"], 3) for s in sols] for sols in (
                solve_clc(START, Z, p4, t4, R1, R2, return_all=True),
                solve_clc(START, q @ Z, q @ p4, q @ t4, R1, R2, return_all=True),
                solve_clc(p4, -t4, START, -Z, R2, R1, return_all=True),
            )]
        for other in sets[1:]:
            np.testing.assert_allclose(other, sets[0], atol=0.01)


def _laid_out(rng, a1, b, a2, R1, R2):
    """A path laid out forward, each turn in a random plane."""
    def turn(t, a, R):
        u = np.cross(t, rng.normal(size=3))
        u /= np.linalg.norm(u)
        to = np.cos(a)*t + np.sin(a)*u
        return R*(np.sin(a)*t + 2*np.sin(a/2)**2*u), to/np.linalg.norm(to)

    t1 = rng.normal(size=3)
    t1 /= np.linalg.norm(t1)
    d1, h = turn(t1, a1, R1)
    d2, t4 = turn(h, a2, R2)
    return t1, d1 + b*h + d2, t4


@pytest.mark.parametrize("kind", ["direct", "first loops", "second loops",
                                  "unequal radii"])
def test_a_short_leg_at_a_long_radius_keeps_its_paths(kind):
    """The leg is the smallest length and the radii the largest, so the roots
    of Eq. 15 have few digits left for it."""
    rng = np.random.default_rng(20270103)
    lost = n = 0
    for dls in (0.1, 0.5, 1, 3, 10):
        for lo, hi in ((1, 10), (10, 30), (30, 100), (100, 500)):
            for _ in range(15):
                R1 = R2 = 30 / np.radians(dls)
                if kind == "unequal radii":
                    R2 = R1 * 10**rng.uniform(-1, 1)
                leg = rng.uniform(lo, hi)
                f = np.sort(rng.uniform(0, 1, 2))
                a1, b, a2 = f[0]*leg/R1, (f[1] - f[0])*leg, (1 - f[1])*leg/R2
                if max(a1, a2) > 3:
                    continue
                if kind == "first loops":
                    a1 = 2*np.pi - a1
                elif kind == "second loops":
                    a2 = 2*np.pi - a2
                t1, p4, t4 = _laid_out(rng, a1, b, a2, R1, R2)
                sols = solve_clc(START, t1, p4, t4, R1, R2, return_all=True)
                n += 1
                if not any(abs(s["total_md"] - (R1*a1 + b + R2*a2))
                           < 1e-3 + 2.1e-6*(R1 + R2) for s in sols):
                    lost += 1
                    assert sols and sols[0]["possibly_incomplete"], (
                        dls, a1, b, a2, R1, R2)
    assert lost <= 0.01 * n


@pytest.mark.parametrize("dls", [0.1, 0.5, 1.0, 3.0])
def test_the_connector_does_not_loop_on_a_short_leg(dls):
    rng = np.random.default_rng(7)
    R = 30 / np.radians(dls)
    for leg in (5.0, 20.0, 60.0, 200.0):
        for _ in range(5):
            f = np.sort(rng.uniform(0.05, 0.95, 2))
            t1, p4, t4 = _laid_out(
                rng, f[0]*leg/R, (f[1] - f[0])*leg, (1 - f[1])*leg/R, R, R)
            c = Connector(pos1=START, vec1=t1, pos2=p4, vec2=t4, dls_design=dls)
            assert c.md_target <= leg + 1e-3 + 2.1e-6 * 2*R
