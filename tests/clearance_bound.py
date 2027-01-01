"""
A proof by branch and bound that no separation factor of ``MahalanobisClearance``
is below a value, for the tests to use in place of a fine scan.

Every pair of survey legs is either proved to hold no factor below the value, or
halved and tried again. The proof for one pair of intervals:

- For any unit vector ``v`` the factor is at least ``(v'd - R) / (k sqrt(v'Sv))``
  (a plane that touches the hole on the near side), so no factor is below ``m``
  if ``v'd - R - m k sqrt(q) > 0`` with ``q = v'Sv``.
- ``sqrt(q) <= (q / c + c) / 2`` for any ``c > 0``, which is linear in ``q``.
- ``d`` and ``S`` differ from their linear interpolation between the interval
  ends by at most ``h^2 / 8`` times the arc curvature, and by the covariance's
  departure at the middle of the interval (doubled, as a margin). What is left
  is linear along each well, so its least value is at a corner.

The margins fall with the square of the interval, so few intervals are left at
each halving.
"""
import numpy as np

from welleng.clearance import MahalanobisClearance


class Intervals:
    """Intervals of a well, as (leg, first fraction, last fraction). The last
    station is a leg of no length."""

    def __init__(self, survey):
        self.curve = MahalanobisClearance._curve(survey)
        self.md = np.append(self.curve[0], self.curve[0][-1])
        self.turn = np.append(np.asarray(survey.dogleg, float)[1:], 0.0)
        self.seen = {}

    def at(self, leg, f):
        """Position and covariance at fraction ``f`` of a leg. The end of a leg
        is taken just inside it: the station there has rounded coordinates, a
        few millimetres off the arc, and starts the next leg."""
        if leg == len(self.md) - 2:
            return self.curve[1][-1], self.curve[2][-1]
        if (leg, f) not in self.seen:
            q = self.md[leg] + f * (self.md[leg + 1] - self.md[leg])
            if f == 1.0:
                q -= 1e-9
            self.seen[leg, f] = MahalanobisClearance._at(self.curve, q)[:2]
        return self.seen[leg, f]

    def bounds(self, items):
        """End positions and covariances of intervals, and by how much each
        may depart from linear between them."""
        p, c, dp, dc = [], [], [], []
        for leg, lo, hi in items:
            (p0, c0), (p1, c1) = self.at(leg, lo), self.at(leg, hi)
            _, mid = self.at(leg, 0.5 * (lo + hi))
            length = (hi - lo) * (self.md[leg + 1] - self.md[leg])
            p.append((p0, p1))
            c.append((c0, c1))
            dp.append(length * (hi - lo) * self.turn[leg] / 8.0)
            dc.append(2.0 * np.linalg.norm(mid - 0.5 * (c0 + c1)))
        return np.array(p), np.array(c), np.array(dp), np.array(dc)


def touching(S, d, R):
    """Unit normal of the ellipsoid of ``S`` where it first touches the sphere
    of radius ``R`` about ``d``, by bisection on ``nu |(S + nu I)^-1 d| = R``."""
    lam, vec = np.linalg.eigh(S)
    x = np.einsum("nji,nj->ni", vec, d)
    D = np.linalg.norm(d, axis=1)
    lo, hi = np.zeros(len(d)), R * lam[:, 2] / np.maximum(D - R, 1e-9)
    for _ in range(50):
        nu = 0.5 * (lo + hi)
        low = nu * np.linalg.norm(x / (lam + nu[:, None]), axis=1) < R
        lo, hi = np.where(low, nu, lo), np.where(low, hi, nu)
    y = np.einsum("nij,nj->ni", vec, x / (lam + hi[:, None]))
    return y / np.linalg.norm(y, axis=1)[:, None]


def nothing_below(ref, off, m, radii, k=3.5, sigma_pa=0.5, Sm=0.3,
                  md_from=-np.inf, halvings=20):
    """True if no pair of points has a separation factor below ``m``, the
    reference taken from measured depth ``md_from`` on. ``radii`` is the sum
    of the two hole radii, each the same all along its well."""
    R = radii + Sm
    wells = Intervals(ref), Intervals(off)
    md = wells[0].md
    pairs = [((a, max(0.0, (md_from - md[a]) / max(md[a + 1] - md[a], 1e-9)), 1.0),
              (b, 0.0, 1.0))
             for a in range(len(md) - 1) if md[a + 1] > md_from
             for b in range(len(wells[1].md) - 1)]
    for _ in range(halvings):
        parts = []
        for well, items in zip(wells, zip(*pairs)):
            unique = sorted(set(items))
            row = {item: n for n, item in enumerate(unique)}
            pick = np.array([row[item] for item in items])
            parts.append([x[pick] for x in well.bounds(unique)])
        (p, cp, dp, dcp), (o, co, do, dco) = parts
        floor = sigma_pa ** 2 * np.eye(3)
        v = touching(cp.mean(axis=1) + co.mean(axis=1) + floor,
                      o.mean(axis=1) - p.mean(axis=1), R)
        gap = (np.einsum("nbi,ni->nb", o, v)[:, None, :]
               - np.einsum("nai,ni->na", p, v)[:, :, None])
        q = (np.einsum("ni,naij,nj->na", v, cp, v)[:, :, None]
             + np.einsum("ni,nbij,nj->nb", v, co, v)[:, None, :]
             + sigma_pa ** 2)
        c = np.sqrt(q.mean(axis=(1, 2)))
        least = (gap - m * k * q / (2.0 * c[:, None, None])).min(axis=(1, 2))
        least -= (R + dp + do + m * k * (0.5 * c + (dcp + dco) / (2.0 * c)))
        pairs = [((a, x, y), (b, z, w))
                 for n in np.flatnonzero(~(least > 0.0))
                 for (a, a0, a1), (b, b0, b1) in [pairs[n]]
                 for x, y in ((a0, 0.5 * (a0 + a1)), (0.5 * (a0 + a1), a1))
                 for z, w in ((b0, 0.5 * (b0 + b1)), (0.5 * (b0 + b1), b1))]
        if not pairs:
            return True
        if len(pairs) > 200_000:
            return False
    return False
