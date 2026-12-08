"""max_radius on parallel tangents (GitHub #353 item 2).

Same-direction parallel tangents with the target ``a`` ahead and ``h`` to the
side: the edge is the S-shaped biarc, two opposite arcs of dogleg
``alpha = 2 atan2(h, a)`` with ``(R1 + R2)(sin alpha, 1 - cos alpha) = (a, h)``,
so ``R1 = (a^2 + h^2) / (2 h (1 + ratio))``. The search capped its bracket at
5 L and returned None for R = 2500.25; a collinear target returned the bracket
floor 0.1.
"""
import numpy as np

from welleng.sawaryn_analytical import max_radius, solve_clc_2d

P1, T = [0.0, 0.0, 0.0], [0.0, 0.0, 1.0]


def _biarc_end(R1, R2, alpha):
    """Axial and lateral advance of two opposite arcs of dogleg alpha."""
    return ((R1 + R2) * np.sin(alpha), (R1 + R2) * (1 - np.cos(alpha)))


def _admissible(R, ratio, p4):
    return [s for s in solve_clc_2d(P1, T, p4, T, R, ratio * R, return_all=True)
            if s["alpha1"] <= np.pi and s["alpha2"] <= np.pi]


def test_parallel_offset_edge_is_the_s_curve_biarc():
    r = max_radius(P1, T, [1.0, 0.0, 100.0], T, ratio=1.0)
    assert r["radius"] == 10001.0 / 4.0
    assert r["beta"] == 0.0 and r["alpha1"] == r["alpha2"]
    a, h = _biarc_end(r["radius"], r["radius2"], r["alpha1"])
    assert abs(a - 100.0) < 1e-9 and abs(h - 1.0) < 1e-9
    # the edge: a CLC with both doglegs <= pi just inside it, none just beyond
    assert _admissible(0.999 * r["radius"], 1.0, [1.0, 0.0, 100.0])
    assert not _admissible(1.001 * r["radius"], 1.0, [1.0, 0.0, 100.0])


def test_parallel_offset_edge_with_unequal_radii():
    r = max_radius(P1, T, [1.0, 0.0, 100.0], T, ratio=2.0)
    assert abs(r["radius"] * 3.0 - 10001.0 / 2.0) < 1e-9
    assert r["radius2"] == 2.0 * r["radius"]
    a, h = _biarc_end(r["radius"], r["radius2"], r["alpha1"])
    assert abs(a - 100.0) < 1e-9 and abs(h - 1.0) < 1e-9


def test_collinear_target_is_reached_at_every_radius():
    r = max_radius(P1, T, [0.0, 0.0, 100.0], T, ratio=1.0)
    assert r["radius"] == np.inf and r["radius2"] == np.inf
    assert (r["beta"], r["alpha1"], r["alpha2"], r["total_md"]) == (
        100.0, 0.0, 0.0, 100.0)


def test_target_behind_on_parallel_tangents_is_none():
    """Reached only with doglegs of exactly pi (two half-turns in different
    planes), which a minimum-curvature station pair cannot represent."""
    assert max_radius(P1, T, [1.0, 0.0, -100.0], T, ratio=1.0) is None
    assert max_radius(P1, T, [1.0, 0.0, 0.0], T, ratio=1.0) is None


def test_antiparallel_u_turn_edge():
    """A 10 m hold then a half-turn lands 100 m across heading back: the edge
    radius is half the offset, 50."""
    r = max_radius(P1, T, [100.0, 0.0, 10.0], [0.0, 0.0, -1.0], ratio=1.0)
    assert abs(r["radius"] - 50.0) < 1e-6
    assert abs(r["beta"] - 10.0) < 1e-6
