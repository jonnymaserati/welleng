"""solve_clc beside an arc of pi: a path can be left out, and the result says so.

Reference: the path itself. Each pose is built forward from known arcs and a
hold (two circular arcs joined by a straight), so the solution it must contain
is known exactly.
"""
import math

import numpy as np

from welleng.sawaryn_analytical import solve_clc


def _arc(p, t, n, r, a):
    p_end = p + r * np.sin(a) * t + r * (1 - np.cos(a)) * n
    return p_end, np.cos(a) * t + np.sin(a) * n


def _pose(a1, a2, r1, r2, beta, tw):
    t1, n1 = np.array([0.0, 0.0, 1.0]), np.array([1.0, 0.0, 0.0])
    p, t = _arc(np.zeros(3), t1, n1, r1, a1)
    p = p + beta * t
    e = np.cross(t, n1)
    e /= np.linalg.norm(e)
    n2 = np.cos(tw) * np.cross(e, t) + np.sin(tw) * e
    p4, t4 = _arc(p, t, n2, r2, a2)
    return t1, p4, t4


def _found(sols, a1, a2, r1, r2, beta):
    return any(abs(s["beta"] - beta) + r1 * abs(s["alpha1"] - a1)
               + r2 * abs(s["alpha2"] - a2) < 1e-2 for s in sols)


def test_a_missing_near_half_turn_path_is_flagged():
    g = np.random.default_rng(32)
    for _ in range(40):
        r1, r2 = g.uniform(200, 1500, 2)
        tw, beta = g.uniform(0, 2 * np.pi), g.uniform(10, 2500)
        a1 = math.pi - math.radians(0.01)
        a2 = math.pi - math.radians(0.01) * g.uniform(0.5, 2)
        t1, p4, t4 = _pose(a1, a2, r1, r2, beta, tw)
        sols = solve_clc(np.zeros(3), t1, p4, t4, r1, r2, return_all=True)
        assert sols
        assert _found(sols, a1, a2, r1, r2, beta) or sols[0]["possibly_incomplete"]


def test_an_ordinary_pose_is_found_and_not_flagged():
    a1, a2, r1, r2, beta = 0.8, 1.3, 600.0, 900.0, 400.0
    t1, p4, t4 = _pose(a1, a2, r1, r2, beta, 0.7)
    sols = solve_clc(np.zeros(3), t1, p4, t4, r1, r2, return_all=True)
    assert _found(sols, a1, a2, r1, r2, beta)
    assert not any(s["possibly_incomplete"] for s in sols)
