import numpy as np
from numpy.linalg import norm
from copy import deepcopy
from functools import lru_cache

try:
    import trimesh
    MESH_MODE = True
except ImportError:
    MESH_MODE = False

from scipy import optimize
from scipy.signal import argrelmin
from scipy.spatial import KDTree
from scipy.spatial.distance import cdist

from .mesh import WellMesh, to_trimesh
from .survey import (
    Survey, _interior_cov_nev, _interpolate_pos_nev,
    _azi_from_grid, slice_survey,
)
from .utils import NEV_to_HLA

# Acceptance criteria (SPE-187073 policy layer) live in a focused module;
# re-exported here because this is where a consumer looks for them.
from welleng.acceptance import (  # noqa: E402,F401
    AcceptanceCriteria, Verdict, classify,
    SF_CRITICAL, SF_REVIEW, SF_EXCLUDE,
    K_HSE, SURFACE_MARGIN_M, PROJECT_AHEAD_SIGMA_M,
)


def _closest_x_on_arc(P0, t0, t1, delta_md, dogleg, Q, eps=1e-9):
    """Closed-form closest MD-offset ``x`` in ``[0, delta_md]`` on a
    minimum-curvature segment's arc to an external NEV point ``Q`` — the
    analytic replacement for the scipy closest-point search.

    A min-curvature segment is a planar circular arc through ``P0`` with unit
    start tangent ``t0``, turning to ``t1`` over subtended angle ``dogleg`` at
    radius ``R = delta_md / dogleg``. Writing the arc as
    ``p(th) = C + R (sin th * a - cos th * b)`` with ``a = t0`` and ``b`` the
    in-plane unit normal (so ``p(0) = P0``, ``C = P0 + R b``), the distance to
    ``Q`` is minimised where ``(Q - C)·a sin th - (Q - C)·b cos th`` is
    maximised, i.e. ``th* = atan2(qa, -qb)`` clamped to ``[0, dogleg]`` (the
    out-of-plane component of ``Q`` is constant in ``th`` and does not move the
    minimiser). Straight segments (``dogleg ~ 0``) reduce to projection of ``Q``
    onto the start tangent. Returns ``x = th* * R``. The angle is evaluated
    scaled by ``kappa = dogleg / delta_md`` (``atan2(d·a kappa, 1 - d·b kappa)``
    with ``d = Q - P0``), so a near-straight segment, where ``R`` is large,
    keeps full precision.

    Validated against the scipy Powell search it replaces to below the
    optimiser's own tolerance (|dx| ~ 1e-6 m, achieved distance identical).
    """
    Q = np.asarray(Q, dtype=float)
    P0 = np.asarray(P0, dtype=float)
    if dogleg < eps:
        return float(np.clip(np.dot(Q - P0, t0), 0.0, delta_md))
    a = t0
    b = t1 - np.dot(t1, t0) * t0
    nb = np.linalg.norm(b)
    if nb < eps:                       # tangents (anti)parallel -> effectively straight
        return float(np.clip(np.dot(Q - P0, t0), 0.0, delta_md))
    b = b / nb
    # Scaled by kappa = 1/R: Q - C = (d - R b) loses the offset d to cancellation
    # against R b when R is large (near-straight segment); kappa*qa = d.a and
    # -kappa*qb = 1 - kappa d.b keep every digit, and atan2 ignores the factor.
    kappa = dogleg / delta_md
    d = Q - P0
    sa = float(np.dot(d, a)) * kappa              # kappa * qa
    sb = 1.0 - float(np.dot(d, b)) * kappa        # -kappa * qb
    # distance is minimised where f(th) = qa sin th - qb cos th is maximised.
    theta_star = float(np.arctan2(sa, sb))    # unconstrained optimum
    if 0.0 <= theta_star <= dogleg:
        theta = theta_star                    # interior optimum -> global min on arc
    else:
        # optimum is off the arc: the min-distance point is an endpoint. Pick the
        # one with the larger f (NOT a naive clamp of theta_star, which can land
        # on the wrong end when the optimum wraps past +/-pi). kappa (f(dogleg) -
        # f(0)) = sa sin(dogleg) - sb 2 sin^2(dogleg/2), free of 1 - cos.
        gain = sa * np.sin(dogleg) - sb * 2.0 * np.sin(0.5 * dogleg) ** 2
        return 0.0 if gain <= 0.0 else float(delta_md)
    return min(theta / kappa, float(delta_md))



def _check_psd(cov, name):
    """Refuse a covariance that is not positive semidefinite.

    ``cov`` is one (3, 3) matrix or a stack of them; ``None`` (no
    covariance) passes. An eigenvalue below ``-1e-9`` times the largest
    magnitude in its matrix is refused: that is far above the rounding of a
    covariance assembled from sums of outer products, and far below any real
    variance. A negative variance would otherwise read as a direction of zero
    or infinite separation, and the separation factor as clear.
    """
    if cov is None:
        return
    c = np.asarray(cov, dtype=float).reshape(-1, 3, 3)
    if not np.all(np.isfinite(c)):
        raise ValueError(f"{name} holds a non-finite value.")
    c = 0.5 * (c + np.swapaxes(c, -1, -2))
    vals = np.linalg.eigvalsh(c)
    floor = -1e-9 * np.max(np.abs(vals), axis=-1)
    bad = np.flatnonzero(vals[:, 0] < floor)
    if bad.size:
        i = int(bad[0])
        raise ValueError(
            f"{name} is not positive semidefinite at station {i} (smallest "
            f"eigenvalue {vals[i, 0]:.6g} m^2); a covariance cannot have a "
            f"negative variance."
        )


def _kop_rule(error):
    """How a source is re-zeroed at a sidetrack's KOP (ISCWSA paragraph 81):
    ``"systematic"`` or ``"random"`` (its accumulation from the KOP down),
    ``"systematic_depth"`` or ``"random_depth"`` (a depth-scale term, kept
    whole below the KOP). Raises ``ValueError`` on a mode it does not know, so
    no term is left out.

    A depth-scale term (``e_DIA`` with only D non-zero) accumulates with
    absolute MD, so its increment from the KOP would understate it."""
    e_dia = error.e_DIA
    depth_only = (
        e_dia.ndim == 2
        and np.all(np.abs(e_dia[:, 1:]) < 1e-10)
        and np.any(np.abs(e_dia[:, 0]) > 1e-10)
    )
    if error.propagation in ('systematic', 'global', 'well'):
        return "systematic_depth" if depth_only else "systematic"
    if error.propagation == 'random':
        return "random_depth" if depth_only else "random"
    raise ValueError(
        f"Error term {error.code!r}: unknown propagation mode "
        f"{error.propagation!r}; it cannot be carried below the KOP.")


def _radius_on_leg(radius, i, t):
    """Hole radius at arc fraction ``t`` along leg ``i``: the preceding
    station's, and the far station's own at the leg end -- the radius
    :meth:`welleng.survey.Survey.interpolate_mds` carries to a point it
    inserts."""
    return float(radius[i + 1] if t >= 1.0 else radius[i])


def _leg_spheres(pos, md):
    """Chord midpoints and half lengths of a path's legs (stations ``j``,
    ``j + 1``): the leg's arc lies within half its length of its chord
    midpoint, since ``|x - mid| <= (|x - P0| + |x - P1|) / 2 <= L / 2`` for a
    point ``x`` on the arc. Where rounded positions put the stations further
    apart than the leg is long, half their distance is taken, so that a leg
    always reaches its own stations. Inputs for :func:`_candidate_legs`."""
    pos = np.asarray(pos, dtype=float)
    length = np.maximum(np.diff(np.asarray(md, dtype=float)),
                        norm(pos[1:] - pos[:-1], axis=1))
    return 0.5 * (pos[1:] + pos[:-1]), 0.5 * length


def _candidate_legs(pos, spheres, p):
    """Legs of a path that can hold its closest point to ``p``.

    ``|p - mid| - L / 2`` bounds a leg's distance to ``p`` from below, and the
    nearest station bounds the minimum from above, so a leg whose bound
    exceeds the nearest station's distance cannot hold the closest point.
    Every other leg is returned. The nearest station alone is not enough: on
    a sparse path the closest point can lie far along a long leg whose
    stations are both distant.
    """
    mid, half = spheres
    d_station = float(norm(np.asarray(pos) - p, axis=1).min())
    lower = norm(mid - p, axis=1) - half
    return np.flatnonzero(lower <= d_station * (1.0 + 1e-12) + 1e-12).tolist()


def _local_minima(v):
    """Indices of the local minima of ``v``, ends included, the first of a run
    of equal values."""
    w = np.concatenate([[np.inf], v, [np.inf]])
    return np.flatnonzero((w[1:-1] < w[:-2]) & (w[1:-1] <= w[2:]))


def _closest_on_chords(a0, a1, b0, b1):
    """Closest points of the straight segments ``a0``-``a1`` and ``b0``-``b1``
    (each (n, 3), or (3,) for one segment against all the others), as
    fractions ``(s, t)`` along them.

    The squared distance is a convex quadratic in ``(s, t)``, so its minimum
    on the unit square is the unconstrained one when that lies inside, and
    otherwise the least of the minima on the four edges, each the projection
    of an end of one segment onto the other. All five are compared. Parallel
    segments have no single interior point and are left to the edges."""
    u, v, w = np.broadcast_arrays(a1 - a0, b1 - b0, a0 - b0)

    def dot(x, y):
        """Row by row dot product."""
        return np.einsum("ji,ji->j", x, y)

    uu, vv, uv, uw, vw = dot(u, u), dot(v, v), dot(u, v), dot(u, w), dot(v, w)
    zero, one = np.zeros_like(vv), np.ones_like(vv)

    def ratio(num, den):
        """``num / den`` clipped to the segment, 0 for a segment of no length."""
        return np.clip(np.divide(num, den, out=np.zeros_like(vv), where=den > 0),
                       0.0, 1.0)

    det = uu * vv - uv ** 2
    skew = det > 1e-12 * uu * vv
    s_in = np.divide(uv * vw - vv * uw, det, out=-one, where=skew)
    t_in = np.divide(uu * vw - uv * uw, det, out=-one, where=skew)
    inside = (s_in >= 0) & (s_in <= 1) & (t_in >= 0) & (t_in <= 1)
    s = np.stack([np.where(inside, s_in, 0.0), zero, one,
                  ratio(-uw, uu), ratio(uv - uw, uu)])
    t = np.stack([np.where(inside, t_in, 0.0), ratio(vw, vv), ratio(vw + uv, vv),
                  zero, one])
    gap = w + s[..., None] * u - t[..., None] * v
    d2 = np.einsum("kji,kji->kj", gap, gap)
    d2[0, ~inside] = np.inf
    k, j = np.argmin(d2, axis=0), np.arange(len(vv))
    return s[k, j], t[k, j]


class Clearance:
    """
    Initialize a `welleng.clearance.Clearance` object.

    Parameters
    ----------
    reference : `welleng.survey.Survey` object
        The current well from which other wells are referenced.
    offset : `welleng.survey.Survey` object
        The other well.
    k : float
        The dimensionless scaling factor that determines the probability
        of well crossing.
    sigma_pa : float
        Quantifies the 1-SD uncertainty in the projection ahead of the
        current survey station. Its value is partially correlated with
        the projection distance, determined as the current survey depth to
        the bit plus the next survey interval. The magnitude of the actual
        uncertainty also depends on the planned curvature and on the actual
        BHA performance at the wellbore attitude in the formation being
        drilled. The project-ahead uncertainty is only an approximation,
        and although it is predominantly oriented normal to the reference
        well, it is mathematically convenient to define sigma_pa as being
        the radius of a sphere.
    Sm : float
        The surface margin term increases the effective radius of the
        offset well. It accommodates small, unidentified errors and helps
        overcome one of the geometric limitations of the separation rule,
        described in the Separation-Rule Limitations section. It also
        defines the minimum acceptable slot separation during facility
        design and ensures that the separation rule will prohibit the
        activity before nominal contact between the reference and offset
        wells, even if the position uncertainty is zero.
    Rr : float, (n,) array or None
        The openhole radius of the reference borehole (in meters). The
        clearance reads the radius from ``reference.radius``; set it there
        (``Survey(radius=...)``). If given, ``Rr`` must equal that radius at
        every station, otherwise a ``ValueError`` is raised. Default None.
    Ro : float, (n,) array or None
        The openhole radius of the offset borehole (in meters), read from
        ``offset.radius``, with the same rule as ``Rr``. Default None.
    kop_depth: float
        The kick-off point (measured) depth along the well bore - the
        default value assures that the first survey station is utilized.

    Raises
    ------
    ValueError
        If either survey's ``cov_nev`` is not positive semidefinite (an
        eigenvalue below ``-1e-9`` times the matrix's largest) or is not
        finite. The message names the survey and the station.

    References
    ----------
    Sawaryn, S. J., Wilson, H.. , Bang, J.. , Nyrnes, E.. , Sentance,
    A.. , Poedjono, B.. , Lowdon, R.. , Mitchell, I.. , Codling, J.. ,
    Clark, P. J., and W. T. Allen. "Well-Collision-Avoidance Separation
    Rule." SPE Drill & Compl 34 (2019): 01–15.
    doi: https://doi.org/10.2118/187073-PA
    """
    def __init__(
        self,
        reference: Survey,
        offset: Survey,
        k: float = 3.5,
        sigma_pa: float = 0.5,
        Sm: float = 0.3,
        Rr: float | np.ndarray | None = None,
        Ro: float | np.ndarray | None = None,
        kop_depth: float = -np.inf,
    ):
        self.reference = reference
        self.offset = offset
        self.k = k
        self.sigma_pa = sigma_pa
        self.Sm = Sm

        _check_psd(reference.cov_nev, "reference.cov_nev")
        _check_psd(offset.cov_nev, "offset.cov_nev")

        self._get_kop_index(kop_depth)
        self._get_ref()
        self._get_radii(Rr, Ro)

        self.ref_nevs = self._get_nevs(self.ref)
        self.offset_nevs = self._get_nevs(self.offset)

    def _get_kop_index(self, kop_depth):
        self.kop_depth = kop_depth
        self.kop_index = np.searchsorted(
            self.reference.md, self.kop_depth, side="left"
        )

    def _get_nevs(self, survey):
        # TODO:
        # - [ ] Take this from the `Survey` where it is already calculated.
        return np.column_stack([survey.n, survey.e, survey.tvd])

    def _get_radii(self, Rr, Ro):
        """
        The radii are the surveys' own (``Survey.radius``). A radius passed
        here as well is checked against the survey's and refused if it
        disagrees, rather than silently ignored.
        """
        self.Rr = self._survey_radius(self.ref, Rr, "Rr", "reference")
        self.Ro = self._survey_radius(self.offset, Ro, "Ro", "offset")

    @staticmethod
    def _survey_radius(survey, given, name, role):
        radius = np.asarray(survey.radius, dtype=float).reshape(-1)
        if given is None:
            return radius
        try:
            given = np.broadcast_to(np.asarray(given, dtype=float), radius.shape)
        except ValueError:
            raise ValueError(
                f"{name} must be a single value or one value per {role} "
                f"survey station."
            ) from None
        if not np.array_equal(given, radius):
            raise ValueError(
                f"{name} disagrees with the {role} survey's radius, which is "
                f"the radius the clearance uses. Set the radius on the {role} "
                f"Survey (radius=) and omit {name}."
            )
        return radius

    def _get_ref_cov_below_kop(self):
        """
        Compute the below-KOP covariance for sidetrack clearance, zeroing
        uncertainty at the KOP per the ISCWSA standard (paragraph 81).

        For depth-scale errors (e_DIA has only D≠0, I=A≈0), the uncertainty
        accumulates proportionally to absolute MD, so delta-sigma would
        underestimate. Instead, use the full accumulated sigma but zero it at
        the KOP station itself. For all other errors, use delta-sigma.

        Returns covariance in Survey convention (n, 3, 3).
        """
        ki = self.kop_index
        errors = self.reference.err.errors.errors
        n_below = len(self.reference.md) - ki
        cov_below = np.zeros((n_below, 3, 3))

        for error in errors.values():
            rule = _kop_rule(error)
            if rule == "systematic":
                sigma = error.sigma_e_NEV[ki:] - error.sigma_e_NEV[ki]
            elif rule == "systematic_depth":
                sigma = error.sigma_e_NEV[ki:].copy()
                sigma[0] = 0.0  # zero uncertainty at KOP
            elif rule == "random":
                cov_below += error.cov_NEV[ki:] - error.cov_NEV[ki:ki + 1]
                continue
            elif rule == "random_depth":
                cov_j = error.cov_NEV[ki:].copy()
                cov_j[0] = 0.0  # zero at KOP
                cov_below += cov_j
                continue
            else:
                continue
            # outer product: (n,3) -> (n,3,3)
            cov_below += sigma[:, :, None] * sigma[:, None, :]

        return cov_below  # (n_below, 3, 3)

    def _kop_cov_nev_at(self, md):
        """Covariance (3, 3) at a measured depth ``md`` below the KOP, with
        the KOP re-zeroing of :meth:`_get_ref_cov_below_kop` applied to the
        reference's interior covariance (``ErrorModel.cov_nev_at``) source by
        source. Equal to that method's value at every station.

        A systematic source the interior carries as a covariance rather than
        a vector (a vertical-hole substitute, or a ring-fenced term) has no
        vector to re-zero; it is interpolated linearly between its re-zeroed
        station covariances, exact at both stations.
        """
        ki = self.kop_index
        err = self.reference.err
        smd = np.asarray(self.reference.md, dtype=float)
        if md <= smd[ki]:
            return np.zeros((3, 3))     # every source is zeroed at the KOP
        terms, _ = err._interior_cov(md, per_source=True)
        i = int(np.clip(np.searchsorted(smd, md) - 1, ki, len(smd) - 2))
        seg = smd[i + 1] - smd[i]
        f = 0.0 if seg == 0.0 else float((md - smd[i]) / seg)
        cov = np.zeros((3, 3))
        for name, error in err.errors.errors.items():
            rule = _kop_rule(error)
            kind, val = terms[name]
            if rule == "systematic" and kind == "vec":
                v = val - error.sigma_e_NEV[ki]
                cov += np.outer(v, v)
            elif rule == "systematic":
                sk = error.sigma_e_NEV[ki]
                a = error.sigma_e_NEV[i] - sk
                b = error.sigma_e_NEV[i + 1] - sk
                cov += (1.0 - f) * np.outer(a, a) + f * np.outer(b, b)
            elif rule == "systematic_depth":
                cov += np.outer(val, val) if kind == "vec" else val
            elif rule == "random":
                c = np.outer(val, val) if kind == "vec" else val
                cov += c - error.cov_NEV[ki]
            elif rule == "random_depth":
                cov += np.outer(val, val) if kind == "vec" else val
        return 0.5 * (cov + cov.T)

    def _get_ref(self):
        if self.kop_index == 0:
            self.ref = self.reference
        else:
            interior = None
            try:
                if (
                    hasattr(self.reference, 'err')
                    and self.reference.err is not None
                ):
                    cov_nev = self._get_ref_cov_below_kop()
                    interior = self._kop_cov_nev_at
                else:
                    cov_nev = self.reference.cov_nev[self.kop_index:]
                cov_hla = (
                    NEV_to_HLA(
                        self.reference.survey_rad[self.kop_index:],
                        cov_nev
                    )
                    if cov_nev is not None else None
                )
            except (IndexError, AttributeError):
                cov_nev, cov_hla = (None, None)
            self.ref = Survey(
                md=self.reference.md[self.kop_index:],
                inc=self.reference.inc_rad[self.kop_index:],
                azi=_azi_from_grid(
                    self.reference.azi_grid_rad[self.kop_index:],
                    self.reference.header),
                n=self.reference.n[self.kop_index:],
                e=self.reference.e[self.kop_index:],
                tvd=self.reference.tvd[self.kop_index:],
                vec=self.reference.vec_nev[self.kop_index:],
                radius=self.reference.radius[self.kop_index:],
                header=self.reference.header,
                cov_nev=cov_nev,
                cov_hla=cov_hla,
                error_model=None,
                start_xyz=[
                    self.reference.x[self.kop_index],
                    self.reference.y[self.kop_index],
                    self.reference.z[self.kop_index],
                    ],
                start_nev=[
                    self.reference.n[self.kop_index],
                    self.reference.e[self.kop_index],
                    self.reference.tvd[self.kop_index],
                    ],
                deg=False,
                unit=self.reference.unit,
                nev=True
            )
            # the reference below the KOP carries no error model; its interior
            # covariance is the model's, re-zeroed at the KOP
            self.ref._cov_nev_at = interior

    @staticmethod
    def _curve(survey):
        """A survey as a general uncertain parametric curve: parameter (measured
        depth), position, covariance field and radius at each station. Nothing
        here is drilling-specific — any two such curves can be compared."""
        md = np.asarray(survey.md, dtype=float)
        # authoritative n/e/tvd positions (as the separation rule uses), NOT
        # survey.pos_nev which is recomputed from md/inc/azi+start.
        pos = np.column_stack([survey.n, survey.e, survey.tvd]).astype(float)
        cov = np.asarray(survey.cov_nev, float).reshape(-1, 3, 3)
        rad = np.asarray(survey.radius, float).reshape(-1)
        return md, pos, cov, rad, survey

    @staticmethod
    def _at(curve, q):
        """Evaluate the continuous curve at parameter (measured depth) q.

        Position is interpolated by **minimum curvature** (the arc kernel,
        ``MinCurve.interpolate``, via ``_interpolate_pos_nev``) — the same wellpath the
        separation rule uses, so the between-station closest approach follows the
        true arc, not the chord. Covariance is the single interior rule
        (:func:`welleng.survey._interior_cov_nev`) the separation-factor path
        uses: the **arc-faithful** ``ErrorModel.cov_nev_at`` when the survey
        carries an error model, the same re-zeroed at the KOP on a sidetrack
        reference, and linear interpolation for a survey supplied with a bare
        ``cov_nev``. Radius is the preceding station's
        (:func:`_radius_on_leg`)."""
        md, pos, cov, rad, survey = curve
        i = int(np.clip(np.searchsorted(md, q, side="right") - 1, 0, len(md) - 2))
        p = _interpolate_pos_nev(survey, float(q - md[i]), i)   # min-curvature
        dm = md[i + 1] - md[i]
        f = 0.0 if dm == 0 else float(np.clip((q - md[i]) / dm, 0.0, 1.0))
        c = _interior_cov_nev(survey, i, float(q - md[i]))
        return p, c, _radius_on_leg(rad, i, f)

    #: largest turn, rad, of a piece of a leg taken as straight when the
    #: approaches of two legs are listed (:meth:`_pieces`)
    _CHORD_TURN = np.radians(10.0)

    def _pieces(self, curve):
        """A curve's stations, and points inside each leg that turns more than
        :attr:`_CHORD_TURN`, as ``(md, position, covariance, leg)``: the
        pieces between them are close to straight. ``leg`` is the leg each
        piece lies in."""
        md, pos, cov, _, survey = curve
        turn = np.asarray(survey.dogleg, float)[1:]
        q, p, c, legs = [], [], [], []
        for a in range(len(md) - 1):
            n = max(1, int(np.ceil(turn[a] / self._CHORD_TURN - 1e-9)))
            for m in range(n):
                f = m / n
                x = f * (md[a + 1] - md[a])
                q.append(md[a] + x)
                p.append(pos[a] if m == 0 else _interpolate_pos_nev(survey, float(x), a))
                c.append((1.0 - f) * cov[a] + f * cov[a + 1])
                legs.append(a)
        return (np.append(q, md[-1]), np.vstack([p, pos[-1:]]),
                np.concatenate([c, cov[-1:]]), np.asarray(legs))

    def _quad_form_inv(self, S, dp):
        """The combined-metric quadratic form ``dp^T S^{-1} dp`` (batched or
        scalar via ``...`` broadcasting) — the core of the Mahalanobis SF.

        Two paths, same result:

        - ``sigma_pa > 0``: ``S = (PSD covariances) + sigma_pa**2 I`` is strictly
          positive-definite, so ``S^{-1} dp`` is a direct linear solve (LU) — much
          cheaper than the eigendecomposition and giving the identical quadratic
          form to floating tolerance. This is the operational path.
        - ``sigma_pa == 0``: ``S`` can be semidefinite, so keep the eigen path with
          its degenerate semantics — a zero-variance direction with a non-zero
          projection is +inf ("clear"), a zero projection contributes 0.

        Equal to the previous eigh implementation in the semidefinite path;
        equal to floating tolerance in the PD path.
        """
        if self.sigma_pa > 0.0:
            sol = np.linalg.solve(S, dp[..., None])[..., 0]
            return np.einsum('...i,...i->...', dp, sol)
        # Degenerate-safe fallback (sigma_pa == 0): a zero eigenvalue with a
        # non-zero projection -> +inf (clear), not 0.
        vals, vecs = np.linalg.eigh(S)
        proj = np.einsum('...ji,...j->...i', vecs, dp)
        with np.errstate(divide='ignore', invalid='ignore'):
            terms = np.where(vals > 0, proj ** 2 / vals, np.inf)
        terms = np.where(np.isclose(proj, 0.0), 0.0, terms)
        return np.sum(terms, axis=-1)

    def _hole_distance(self, S, d, R):
        """Least Mahalanobis distance, in the metric of ``S``, from the origin
        to the sphere of radius ``R`` about ``d``: ``S`` is (n, 3, 3), ``d``
        (n, 3), ``R`` (n,).

        The least of ``sqrt((d - b)' S^-1 (d - b))`` over ``|b| <= R``. It is 0
        where ``|d| <= R``. Elsewhere the nearest point of the sphere is
        ``d - b`` with ``b = (I + mu S)^-1 d``, for the one ``mu > 0`` at which
        ``|b| = R``. ``1/|b|`` is concave and rises with ``mu``, so Newton's
        method on it from a ``mu`` below the root climbs to the root without
        passing it. The start is the root's lower bound
        ``(|d| - R) / (R n'Sn)``, ``n = d/|d|`` (Jensen's inequality), which is
        the root itself when ``S`` is isotropic.

        The distance is then taken as ``(v'd - R) / sqrt(v'Sv)``, ``v = b/|b|``.
        For any unit ``v`` that is the distance to a plane that touches the
        sphere on the near side, so an unfinished root reads low, never high.

        Along directions in which ``S`` has no variance the point cannot move:
        where ``d`` is longer than ``R`` in those alone, the distance is
        infinite (clear).
        """
        out = np.zeros(len(d))
        D = np.sqrt(np.einsum("ni,ni->n", d, d))
        apart = (D > R) & (D > 0.0)
        plain = apart & (R <= 0.0)          # no hole: the centre itself
        if plain.any():
            out[plain] = np.sqrt(np.maximum(
                0.0, self._quad_form_inv(S[plain], d[plain])))
            apart &= ~plain
        if not apart.any():
            return out
        d, D, R = d[apart], D[apart], R[apart]
        lam, vec = np.linalg.eigh(S[apart])
        lam = np.where(lam > 1e-14 * lam[:, -1:], lam, 0.0)
        p = np.einsum("nji,nj->ni", vec, d)     # d along the axes of S
        p2 = p * p
        value = np.full(len(d), np.inf)
        near = np.ones(len(d), dtype=bool)
        if not lam.all():
            near = np.einsum("ni,ni->n", p2, lam == 0.0) <= R * R
            p2, lam, D, R = p2[near], lam[near], D[near], R[near]
        mu = (D - R) * D * D / (R * np.einsum("ni,ni->n", lam, p2))
        for _ in range(50):
            w = 1.0 / (1.0 + mu[:, None] * lam)
            b2 = p2 * w * w                     # squares of b along the axes
            size = np.sqrt(np.einsum("ni->n", b2))
            if (size - R <= 1e-9 * R).all():
                break
            mu = mu + (size - R) * size * size / (
                R * np.einsum("ni,ni,ni->n", lam, b2, w))
        value[near] = np.maximum(
            0.0, np.einsum("ni,ni->n", p2, w) - R * size
        ) / np.sqrt(np.einsum("ni,ni->n", lam, b2))
        out[apart] = value
        return out

    def _sf_point(self, pr, cr, rr, po, co, ro):
        """Mahalanobis separation factor between two single uncertain points
        with their holes — the general kernel (scalar; used by the narrowphase).

        Parameters
        ----------
        pr, po : (3,) array — reference and offset positions (NEV).
        cr, co : (3, 3) array — their covariances (NEV).
        rr, ro : float — their hole radii.

        Notes
        -----
        The least scaled distance to any point within the combined radii +
        surface margin of the offset's centre (:meth:`_hole_distance`), in the
        combined covariance plus the isotropic project-ahead floor
        ``sigma_pa**2 I``. A physical overlap (centres within the radii)
        returns 0. With ``sigma_pa=0`` and a direction of no variance (perfectly
        known), wells further apart in it than the radii are infinitely many
        sigma away (clear). Matches :meth:`_sf_row`.
        """
        S = cr + co + (self.sigma_pa ** 2) * np.eye(3)
        return float(self._hole_distance(
            S[None], (po - pr)[None], np.array([rr + ro + self.Sm]))[0]) / self.k

    def _sf_row(self, pr, cr, rr, Op, Oc, Ro):
        """Exact (Mahalanobis) separation factor of one reference point against
        ALL offset points (vectorised) — the broadphase scan."""
        S = cr + Oc + (self.sigma_pa ** 2) * np.eye(3)
        return self._hole_distance(S, Op - pr, rr + Ro + self.Sm) / self.k

    def _pedal_sf_row(self, pr, cr, rr, Op, Oc, Ro):
        """Pedal / support-function (ISCWSA separation-rule) separation factor of
        one reference point against ALL offset points (vectorised). The combined
        ellipsoid is characterised by its support function ``h(u)=sqrt(u'Su)`` in
        the centre-to-centre direction ``u``; this over-states the true reach, so
        it is never larger than :meth:`_sf_row` (Kantorovich)."""
        d = Op - pr
        D = np.linalg.norm(d, axis=1)
        S = cr + Oc                               # combined covariance (no floor in h)
        dSd = np.einsum('oi,oij,oj->o', d, S, d)  # = D^2 * u'Su
        with np.errstate(divide='ignore', invalid='ignore'):
            h2 = np.where(D > 0, dSd / D ** 2, 0.0)
        num = np.maximum(D - (rr + Ro + self.Sm), 0.0)
        sf = num / (self.k * np.sqrt(h2 + self.sigma_pa ** 2))
        sf[D == 0] = 0.0
        return sf

    def sf_vs_md(self):
        """Separation-factor-versus-MD profiles for both methods along the
        reference well — a single consistent computation, inherited by every
        ``Clearance`` subclass.

        At each reference station, returns the minimum over the offset stations of
        (i) the pedal / support-function separation factor (the ISCWSA separation
        rule) and (ii) the exact combined-ellipsoid Mahalanobis separation factor,
        evaluated over the *same* station pairing with this clearance's ``k``,
        ``Sm`` and ``sigma_pa``. Because only the metric differs, the exact factor
        is ``>=`` the pedal factor at every station (Kantorovich). Comparing two
        different ``Clearance`` subclasses station-by-station is **not**
        apples-to-apples — they pair reference/offset and resolve closest approach
        differently, and their profiles can appear to cross.

        Returns
        -------
        md : (N,) ndarray
            Reference-well measured depth at each station.
        pedal_sf : (N,) ndarray
            Pedal / support-function (ISCWSA separation-rule) separation factor.
        mahalanobis_sf : (N,) ndarray
            Exact combined-ellipsoid (Mahalanobis) separation factor.
        """
        Rmd, Rp, Rc, Rr, _ = self._curve(self.ref)
        _, Op, Oc, Ro, _ = self._curve(self.offset)
        ped = np.empty(len(Rp))
        mah = np.empty(len(Rp))
        for i in range(len(Rp)):
            ped[i] = self._pedal_sf_row(Rp[i], Rc[i], Rr[i], Op, Oc, Ro).min()
            mah[i] = self._sf_row(Rp[i], Rc[i], Rr[i], Op, Oc, Ro).min()
        return Rmd, ped, mah


class IscwsaClearance(Clearance):
    """
    The ISCWSA separation factor between a reference and an offset well
    (Sawaryn et al., 2017, SPE-187073-MS): the centre-to-centre distance less
    the two radii and the surface margin, over k times the pedal-curve radius
    of the two wells' covariances summed, with the project-ahead uncertainty.
    The two covariances are summed as independent, as the rule and the ISCWSA
    common practice prescribe (Current Common Practice in Collision Avoidance
    Calculations, 2017, §2.9).

    Reference: the ISCWSA standard set of well paths for evaluating clearance
    scenarios (r4, 17 May 2017) lists Rev 4 covariances generated with the
    first station's attitude error over the whole first leg and the surface
    position exact. With ``SurveyHeader(first_station_allowance=True,
    tie_on=True)`` on its surface wells, and each well's grid convergence at
    its own slot as the set states it, the separation factors reproduce to
    within 0.002 wherever they are below 10; with the default header, which
    follows ISCWSA's Rev 4 example calculator, to within 0.01. Its sidetrack
    (offset 10) takes ``first_station_allowance="uncorrelated"`` and is
    compared with ``kop_depth`` at the kick-off, which re-zeros the reference
    there: both wells' pedal-curve radii then agree with the set's to its
    two-decimal rounding. The set computes its factors from those rounded
    radii, which bounds the agreement where the radii are small.

    Parameters:
    -----------
    clearance_args: List
        See 'welleng.clearance.Clearance` for args.
    minimize_sf: bool
        If `True` (default), every reference leg is searched for
        separation-factor minima (sampled, then refined by bounded search;
        see `get_sf_mins`) and each one below both stations of its leg is
        inserted into `ref` as an interpolated station with
        its position, attitude and covariance interpolated on the arc
        (`Survey.interpolate_mds`). The value reported there is the minimum
        the search found.
    clearance_kwargs: dict
         See 'welleng.clearance.Clearance` for kwargs.

    Attributes:
    -----------
    Ro : array of floats
        The radius of the offset well at each station of the off well.
    Rr : array
        The radius of the reference well at each station on the ref well.
    sf : array of floats
        The calculated Separation Factor to the closest point on the offset
        well for each station on the reference well.
    Sm : float
        The surface margin term increases the effective radius of the
        offset well. It accommodates small, unidentified errors and helps
        overcome one of the geometric limitations of the separation rule,
        described in the Separation-Rule Limitations section. It also
        defines the minimum acceptable slot separation during facility
        design and ensures that the separation rule will prohibit the
        activity before nominal contact between the reference and offset
        wells, even if the position uncertainty is zero.
    calc_hole: array of floats
        The calculated combined equivalent radius of the two well bores, i.e.
        the sum or their radii plus margins.
    closest:
        The closest point on the `off` well from each station on the ref well.
    distance_cc:
        The closest center to center distance for each station on the `ref`
        well to the `off` well.
    eou_boundary:
        The sum of the ellipse of uncertainty radii of the `ref` and `off`
        wells.
    eou_separation:
        The distance between the ellipses of uncertainty of the `ref` and `off`
        wells.
    hoz_bearing:
        The horizontal bearing between the closest points in radians.
    hoz_bearing_deg:
        The horizontal bearing between the closest points in degrees.
    idx: int
        The index of the closest point on the `off` well for each station on
        the `ref` well.
    masd:
        The Minimum Allowable Separation Distance from the `ref` well.
    off: Survey
        The offset well `Survey`.
    off_pcr:
        The Pedal Curve Radii for each station on the `off` well.
    off_cov_hla:
        The covariance matrix in the HLA domain for each station of the `off`
        well.
    off_cov_nev:
        The covariance matrix in the NEV domain for each station of the `off`
        well.
    off_nevs:
        The NEV coordinates of the `off` well.
    offset: Survey
        The initial `offset` well `Survey`.
    offset_nevs:
        The initial NEV coordinates of the `offset` well.
    ref: Survey
        The `ref` well `Survey`.
    ref_pcr:
        The Pedal Curve Radii for each station on the `ref` well.
    ref_cov_hla:
        The covariance matrix in the HLA domain for each station of the `ref`
        well.
    ref_cov_nev:
        The covariance matrix in the NEV domain for each station of the `ref`
        well.
    ref_nevs:
        The NEV coordinates of the `ref` well.
    reference: Survey
        The initial `reference` well `Survey`.
    reference_nevs:
        The initial NEV coordinates of the `reference` well.
    sf:
        The Separation Factor between the closest point on the `off` well for
        each station on the `ref` well.
    toolface_bearing:
        The toolface bearing in radians from each station on the `ref` well to
        the closest point on the `off` well.
    trav_cyl_azi_deg:
        The heading in degrees from each station on teh `ref` well to the
        closest point on the `off` well.
    wellbore_separation:
        The distance between the edge of the wellbore for each station on the
        `ref` well to the closest point on the `off` well.

    Methods
    -------
    get_lines()
        Generate line data for visualizing clearance between wells.
    get_sf_mins()
        Compute minimum separation factor indices and values.
    """
    def __init__(
        self,
        *clearance_args,
        minimize_sf=None,
        **clearance_kwargs
    ):
        # TODO:
        # - [ ] Can probably remove the `offset` Survey since `off` is a copy.
        # - [ ] Can probably remover the `_nev*` attrs and instead reference
        # the onces in the `Survey` instances.

        super().__init__(*clearance_args, **clearance_kwargs)

        minimize_sf = True if minimize_sf is None else minimize_sf

        # For sidetrack offset wells (starting at non-zero MD), correct the
        # covariance to include the missing drkplus1(0)*e(0) contribution that
        # is zeroed in the standard error model (which assumes tie-in at surface)
        self._off_cov_nev_corrected = None
        self._off_cov_hla_corrected = None
        self._compute_off_cov_sidetrack_correction()

        # get closest survey station in offset well for each survey
        # station in the reference well
        self.idx = np.argmin(
            cdist(
                self.ref_nevs, self.offset_nevs
            ), axis=-1
        )

        # iterate to find closest point on offset well between
        # survey stations
        self._get_closest_points()
        self.off_nevs = self._get_nevs(self.off)

        # get the unit vectors and horizontal bearing between the wells
        self._get_delta_nev_vectors()

        # make the covariance matrices
        self._get_covs()

        # get the PCRs
        self._get_PCRs()

        # calculate sigmaS
        self.sigmaS = np.sqrt(self.ref_pcr ** 2 + self.off_pcr ** 2)

        # calculate combined hole radii
        self._get_calc_hole()

        # calculate Ellipse of Uncertainty Boundary
        self.eou_boundary = (
            self.k * np.sqrt(self.sigmaS ** 2 + self.sigma_pa ** 2)
        )

        # calculate distance between well bores
        self.wellbore_separation = (
            self.distance_cc.T - self.calc_hole - self.Sm
        )

        # calculate the Ellipse of Uncertainty Separation
        self.eou_separation = (
            self.wellbore_separation - self.eou_boundary
        )

        # calculate the Minimum Allowable Separation Distance
        self.masd = (
            self.eou_boundary + self.calc_hole + self.Sm
        )

        self.sf = np.array(
            self.wellbore_separation / self.eou_boundary,
        )

        # check for minima
        if minimize_sf:
            self.get_sf_mins()

    @staticmethod
    def _interior_cov(survey, idx, x):
        """Covariance at an interior point ``x`` along the leg starting at
        station ``idx`` of ``survey`` -- the single interior-covariance rule,
        :func:`welleng.survey._interior_cov_nev` (analytical ``cov_nev_at``
        with an error model, linear by arc fraction without one).
        """
        return _interior_cov_nev(survey, idx, x)

    def _offset_point(self, oi, xo, bound):
        """Position and arc fraction of the point ``xo`` along offset leg
        ``oi``. A point at the leg's far end is station ``oi + 1`` itself.

        Each leg is anchored on its own first station, so the far end of leg
        ``oi`` computed along the arc differs from the stored station
        ``oi + 1`` by the rounding of the supplied positions. Taking the arc
        end would give that station two positions, and the closest point
        would jump between them as the reference point moves.
        """
        if bound > 0 and xo >= bound * (1.0 - 1e-12):
            return self.offset_nevs[oi + 1], 1.0
        return (_interpolate_pos_nev(self.offset, xo, oi),
                xo / bound if bound > 0 else 0.0)

    def _closest_offset_point(self, p, legs):
        """Closest point to ``p`` over the offset legs ``legs``, as
        ``(leg, position, arc fraction, distance, along-leg distance)``.

        A leg whose closest point is clamped to a station it shares with
        another leg in ``legs`` is not a candidate when that other leg has an
        interior closest point: the station is also the other leg's end, so
        on one continuous path that interior point is at least as close. The
        legs are anchored on their own first stations, so the two copies of a
        station differ by the supplied positions' rounding, and without this
        rule the choice could flip to the wrong copy.
        """
        cands = []
        for oi in legs:
            bound = self.offset.md[oi + 1] - self.offset.md[oi]
            # analytic closest point on the offset arc (local frame, same as
            # _get_closest_points)
            xo = _closest_x_on_arc(
                self._off_local_pos[oi], self._off_local_tan[oi],
                self._off_local_tan[oi + 1], bound,
                self.offset.dogleg[oi + 1], p)
            pos, t = self._offset_point(oi, xo, bound)
            station = oi if t == 0.0 else oi + 1 if t == 1.0 else None
            cands.append((oi, pos, t, float(norm(pos - p)), station,
                          bound if t == 1.0 else xo))
        interior = {c[0] for c in cands if c[4] is None}
        keep = [c for c in cands
                if c[4] is None or not ({c[4] - 1, c[4]} - {c[0]}) & interior]
        # on a tie (both legs at their shared station) take the later leg,
        # where that station is the start and needs no arc
        best = min(keep or cands, key=lambda c: (c[3], -c[0]))
        return best[:4] + best[5:]

    def _get_sf_min(self, x, i, delta_md):
        # scipy.optimize.minimize passes x as a 1-element array; extract scalar
        x = float(np.asarray(x).ravel()[0])
        if x == 0.0:
            return self.sf[i]
        if x == -delta_md[0]:
            return self.sf[i - 1]
        if x == delta_md[1]:
            return self.sf[i + 1]

        if x < 0:
            ii = i - 1
            xx = delta_md[0] + x
        else:
            ii = i
            xx = x

        # Interpolated reference position and covariance — no Survey needed
        ref_pos = _interpolate_pos_nev(self.ref, xx, ii)
        ref_cov = self._interior_cov(self.ref, ii, xx)
        ref_r = _radius_on_leg(self.Rr, ii, xx / delta_md[0 if x < 0 else 1])

        # Find closest point on offset in the two intervals around self.idx[i]
        off_idx = self.idx[i]
        n_off = len(self.offset.md)

        legs = sorted(
            set(range(max(0, off_idx - 1), min(off_idx + 1, n_off - 2) + 1))
            | set(_candidate_legs(self.offset_nevs, self._off_spheres,
                                  ref_pos)))
        oi, off_pos, t_mult, best_dist, xo = self._closest_offset_point(
            ref_pos, legs)
        best_u = off_pos - ref_pos
        # the pedal path's own offset covariance, so the value minimised here
        # is the value reported after insertion
        best_off_cov = self._offset_cov_nev(oi, xo, t_mult)
        best_off_r = _radius_on_leg(self.Ro, oi, t_mult)

        dist = best_dist
        # below 1e-10 m the separation has no direction: its variance is taken
        # as 0, as the station separation factor takes it (its unit vector is 0
        # at zero distance), so the two agree and an overlap reads negative
        u = best_u / dist if dist >= 1e-10 else np.zeros(3)
        ref_pcr = np.sqrt(max(0.0, float(u @ ref_cov @ u)))
        off_pcr = np.sqrt(max(0.0, float(u @ best_off_cov @ u)))
        sigma_s = np.sqrt(ref_pcr ** 2 + off_pcr ** 2)
        eou = self.k * np.sqrt(sigma_s ** 2 + self.sigma_pa ** 2)
        # the pedal separation factor, Sm included: the minimum found here is
        # the minimum of the value reported; a zero eou divides as the station
        # array does (-inf for an overlap)
        with np.errstate(divide="ignore", invalid="ignore"):
            return float(np.float64(dist - ref_r - best_off_r - self.Sm) / eou)

    def _approaches(self):
        """For each reference leg, the distances (m) from its first station at
        which to sample it: where it comes closest to the offset, one for each
        separate approach, found in closed form on near-straight pieces of
        both wells (:func:`_closest_on_chords`), and points either side at
        multiples of the gap there. As the wells pass, the direction between
        them turns over a length set by the gap, and an uncertainty longer in
        one direction can give a dip on each side of the approach."""
        rq, rp, _, rleg = self._pieces(self._curve(self.ref))
        _, op, _, _ = self._pieces(self._curve(self.offset))
        out = [[] for _ in range(len(self.ref.md) - 1)]
        for a, leg in enumerate(rleg):
            s, t = _closest_on_chords(rp[a], rp[a + 1], op[:-1], op[1:])
            gap = norm(rp[a] + s[:, None] * (rp[a + 1] - rp[a])
                       - op[:-1] - t[:, None] * (op[1:] - op[:-1]), axis=1)
            start = rq[a] - float(self.ref.md[leg])
            length = float(self.ref.md[leg + 1]) - float(self.ref.md[leg])
            for b in _local_minima(gap):
                x = start + s[b] * (rq[a + 1] - rq[a])
                if 1e-3 < x < length - 1e-3:
                    out[leg].append(x)
                    out[leg].extend(x + self._SF_APPROACH_STEPS * gap[b])
        return out

    #: points sampled either side of an approach, in multiples of its gap
    _SF_APPROACH_STEPS = np.array([m * d for d in (0.25, 0.5, 1, 2, 4, 8)
                                   for m in (-1, 1)])

    #: separation factors sampled inside each reference leg before refining
    _SF_LEG_SAMPLES = 8

    def _leg_minima(self, j, whole_leg, approaches=()):
        """The separation-factor minima inside reference leg ``j`` (stations
        ``j`` and ``j + 1``) that lie strictly below both its stations'
        values, as ``(md, sf)`` pairs.

        The leg is sampled at :attr:`_SF_LEG_SAMPLES` interior points and
        around each of its approaches to the offset (``approaches``, distances
        from station ``j``, :meth:`_approaches`), and every sampled local minimum (stations included as
        the ends) is refined by Brent between its neighbouring samples. With
        ``whole_leg`` bounded Brent also searches the whole leg. A crossing is
        an approach however narrow it is, so it is sampled where it is
        closest and not only where the samples fall. Each leg is
        searched on its own: the separation factor has a kink at a station,
        where the reference leg changes. The strict comparison with the
        stations keeps a degenerate leg (a sidetrack's kick-off, where the
        wells share a hole) from producing a point.
        """
        sf = np.ravel(self.sf)
        length = float(self.ref.md[j + 1] - self.ref.md[j])
        if not length > 0.0:
            return []
        delta_md = np.array([0.0, length])

        def f(x):
            """Separation factor at MD offset ``x`` (m) from station ``j``."""
            return self._get_sf_min(np.array([x]), j, delta_md)

        xs = np.linspace(0.0, length, self._SF_LEG_SAMPLES + 2)  # grid-lint: ok seeds
        xs = np.unique(np.concatenate(
            [xs, [x for x in approaches if 1e-3 < x < length - 1e-3]]))
        vals = np.array([sf[j]] + [f(x) for x in xs[1:-1]] + [sf[j + 1]])
        floor = min(sf[j], sf[j + 1])
        # each sampled local minimum between its samples, and the whole leg
        # where asked
        found = []
        searches = [dict(bounds=(0.0, length), method="bounded",
                         options={"xatol": 1e-6})] if whole_leg else []
        # A dip between a station and the sample next to it shows in no sample:
        # there the station reads below that sample and the factor falls on
        # leaving the station. The slope is taken inside the leg, as rounded
        # station data can make a small step at the station itself.
        step = 1e-4 * length
        for low, x, dx, side in ((vals[0] <= vals[1], step, step, xs[:2]),
                                 (vals[-1] <= vals[-2], length - step, -step, xs[-2:])):
            if low and f(x + dx) < f(x):
                searches.append(dict(bounds=tuple(side), method="bounded",
                                     options={"xatol": 1e-6}))
        for k in range(1, len(xs) - 1):
            if vals[k] < vals[k - 1] and vals[k] < vals[k + 1]:
                # three points around a dip: Brent stays in it
                searches.append(dict(bracket=tuple(xs[k - 1:k + 2]), method="brent",
                                     options={"xtol": 1e-9}))
            elif vals[k] <= vals[k - 1] and vals[k] <= vals[k + 1]:
                searches.append(dict(bounds=(xs[k - 1], xs[k + 1]), method="bounded",
                                     options={"xatol": 1e-6}))
        for search in searches:
            res = optimize.minimize_scalar(f, **search)
            x, v = float(res.x), float(res.fun)
            if v < floor and 0.0 < x < length:
                found.append((float(self.ref.md[j]) + x, v))
        # one point per minimum, the lowest: two seeds can refine to the same one
        points = []
        for md, v in sorted(found):
            if points and md - points[-1][0] <= 1e-3:
                points[-1] = min(points[-1], (md, v), key=lambda p: p[1])
            else:
                points.append((md, v))
        return points

    def get_sf_mins(self):
        """
        Find the separation-factor minima between reference stations and
        insert them into the reference.

        Every reference leg is sampled and searched (:meth:`_leg_minima`),
        not only the legs next to a station that is itself a local minimum:
        an approach can dip inside a leg whose two stations both read higher
        than a station elsewhere. The legs next to a local-minimum station
        are also searched whole. A minimum is inserted where it is strictly
        below both stations of its leg.

        Modifies the `sf` attribute to include the interpolated minimum `sf`
        values.
        """
        sf = np.ravel(self.sf)
        n = sf.size
        # a station that is a local minimum (an end station below its one
        # neighbour included): both its legs are also searched whole
        local = set(np.atleast_1d(argrelmin(sf)[0]).tolist())
        if n > 1:
            local.update(i for i, k in ((0, 1), (n - 1, n - 2)) if sf[i] < sf[k])
        sf_interpolated = []
        approaches = self._approaches()
        for j in range(n - 1):
            sf_interpolated.extend(
                self._leg_minima(j, whole_leg=bool({j, j + 1} & local),
                                 approaches=approaches[j]))

        if bool(sf_interpolated):
            # Insert the minima into the reference with the ONE interpolation:
            # positions, angles, radius, flags and -- the point of it --
            # covariance from the interior-covariance rule, not zeros.
            self.ref = self.ref.interpolate_mds(
                sorted(md for md, _ in sf_interpolated))

            clearance_args = (deepcopy(self.ref), self.offset)
            clearance_kwargs = dict(
                k=self.k,
                sigma_pa=self.sigma_pa,
                Sm=self.Sm,
                kop_depth=self.kop_depth
            )

            # Recalculate all the class lists for the interpolated results
            clearance = IscwsaClearance(
                *clearance_args, **clearance_kwargs, minimize_sf=False
            )

            # Set self vars to clearance vars
            for k, v in clearance.__dict__.items():
                setattr(self, k, v)

            pass

    def get_lines(self):
        """
        Extracts the closest points between wells for each survey section.
        """
        points = [
            [
                c[0],
                list(c[4])
            ]
            for c in self.closest
        ]

        start_points = []
        end_points = []

        [(start_points.append(p[0]), end_points.append(p[1])) for p in points]

        return np.array([
            np.vstack(start_points).tolist(), np.vstack(end_points).tolist()
        ])

    def _get_closest_points(self):
        """
        Determines the point between pairs of subsequent survey stations on
        the offset well that is closest to each survey stations on the
        reference well.
        """
        # Offset positions + unit tangents in the SAME local (n, e, tvd) frame
        # that `_get_nevs` and `_interpolate_pos_nev` use -- NOT `pos_nev`/
        # `vec_nev`, which the header transform can datum/grid-shift into a
        # different frame (they coincide only for a default header).
        _oi = np.asarray(self.offset.inc_rad, float)
        _oa = np.asarray(self.offset.azi_grid_rad, float)
        self._off_local_pos = self.offset_nevs
        self._off_local_tan = np.column_stack([
            np.sin(_oi) * np.cos(_oa), np.sin(_oi) * np.sin(_oa), np.cos(_oi)
        ])
        self._off_spheres = _leg_spheres(self.offset_nevs, self.offset.md)

        closest = []
        off_radius = []
        for j, (i, station) in enumerate(zip(
            self.idx, self.ref_nevs.tolist()
        )):
            # Closest point on the two offset segments straddling the coarse
            # nearest station `i`, and on any other leg that can be closer
            # (`_candidate_legs`) -- analytic point-to-arc (the min-curvature
            # segment is a planar circular arc, so the closest point is
            # closed-form). `x*` in [0, seg_md], `f*` the achieved
            # centre-to-centre distance.
            legs = sorted(
                {leg for leg in (i - 1, i)
                 if 0 <= leg < len(self.offset_nevs) - 1}
                | set(_candidate_legs(self.offset_nevs, self._off_spheres,
                                      np.asarray(station))))
            oi, pos, t_mult, dist, xo = self._closest_offset_point(
                station, legs)
            off_radius.append(_radius_on_leg(self.Ro, oi, t_mult))
            closest.append((
                station,
                self.offset.md[oi] + xo,
                (xo, dist),
                self._offset_cov_nev(oi, xo, t_mult),
                pos,
            ))

        self.closest = closest
        self._off_radius = np.array(off_radius)
        # angles at the closest points from the arc kernel, all at once
        md = np.array([r[1] for r in self.closest])
        _, inc, azi = self.offset.interpolate(md, angles=True)
        n, e, tvd = np.array([r[4] for r in self.closest]).T
        x, y, z = e, n, tvd

        cov_nev = np.array([r[3] for r in self.closest])

        self.off = Survey(
            md=md,
            inc=inc,
            azi=_azi_from_grid(azi, self.offset.header),
            n=n,
            e=e,
            tvd=tvd,
            header=self.offset.header,
            error_model=None,
            cov_nev=cov_nev,
            start_xyz=[x[0], y[0], z[0]],
            start_nev=[n[0], e[0], tvd[0]],
            deg=False,
            unit=self.offset.unit
        )

    def _compute_off_cov_sidetrack_correction(self):
        """
        Per the ISCWSA standard (paragraph 81), uncertainty for sidetrack
        clearance is zeroed at the KOP for both wells. The offset well's error
        model already starts from MD[0] with sigma[0]=0, which correctly gives
        zero uncertainty at the sidetrack point. No additional correction is
        needed.
        """
        return

    def _offset_cov_nev(self, oi, xo, t):
        """Offset covariance (3, 3) at the point ``xo`` along leg ``oi``
        (arc fraction ``t``): the station's own at a leg end, otherwise the
        single interior-covariance rule (:func:`welleng.survey._interior_cov_nev`,
        the error model's ``cov_nev_at`` when the offset carries one), the
        rule the reference side and ``interpolate_mds`` use.
        """
        cov = np.asarray(self.offset.cov_nev).reshape(-1, 3, 3)
        if t == 0.0:
            return cov[oi]
        if t == 1.0:
            return cov[oi + 1]
        return self._interior_cov(self.offset, oi, xo)

    def _get_delta_nev_vectors(self):
        temp = self.off_nevs - self.ref_nevs

        # Center to Center distance between reference survey station and
        # closest point in the offset well
        self.distance_cc = norm(temp, axis=-1).reshape(-1, 1)

        with np.errstate(divide='ignore', invalid='ignore'):
            self.ref_delta_nevs = np.nan_to_num(
                temp / self.distance_cc,
                posinf=0.0,
                neginf=0.0
            )

        temp = self.ref_nevs - self.off_nevs
        with np.errstate(divide='ignore', invalid='ignore'):
            self.off_delta_nevs = np.nan_to_num(
                temp / self.distance_cc,
                posinf=0.0,
                neginf=0.0
            )

        self.hoz_bearing = np.arctan2(
            self.ref_delta_nevs[:, 1], self.ref_delta_nevs[:, 0]
        )
        self.hoz_bearing = (
            (np.around(self.hoz_bearing, 6) + np.pi * 2) % (np.pi * 2)
        )

        self.hoz_bearing_deg = (np.degrees(self.hoz_bearing) + 360) % 360

        self._get_delta_hla_vectors()

        self.toolface_bearing = np.arctan2(
            self.ref_delta_hlas[:, 1], self.ref_delta_hlas[:, 0]
        )
        self.toolface_bearing = (
            (np.around(self.toolface_bearing, 6) + np.pi * 2) % (np.pi * 2)
        )

        self.toolface_bearing_deg = (
            np.degrees(self.toolface_bearing) + 360
        ) % 360

        self._traveling_cylinder()

        self.distance_cc = self.distance_cc.reshape(-1)

    def _get_delta_hla_vectors(self):
        self.ref_delta_hlas = NEV_to_HLA(
            self.ref.survey_rad, self.ref_delta_nevs, cov=False
        )
        self.off_delta_hlas = NEV_to_HLA(
            self.off.survey_rad, self.off_delta_nevs, cov=False
        )

    def _get_covs(self):
        self.ref_cov_hla = self.ref.cov_hla
        self.ref_cov_nev = self.ref.cov_nev
        self.off_cov_hla = self.off.cov_hla
        self.off_cov_nev = self.off.cov_nev

    def _get_PCRs(self):
        ref_cov = self.ref_cov_nev.reshape(-1, 3, 3)
        off_cov = self.off_cov_nev.reshape(-1, 3, 3)
        self.ref_pcr = np.sqrt(np.einsum(
            'ni,nij,nj->n', self.ref_delta_nevs, ref_cov, self.ref_delta_nevs
        ))
        self.off_pcr = np.sqrt(np.einsum(
            'ni,nij,nj->n', self.off_delta_nevs, off_cov, self.off_delta_nevs
        ))

    def _get_calc_hole(self):
        self.calc_hole = self.Rr + self._off_radius

    def _traveling_cylinder(self):
        """
        Calculates the azimuthal data for a traveling cylinder plot.
        """
        self.trav_cyl_azi_deg = (
            self.reference.azi_grid_deg[self.kop_index:]
            + self.toolface_bearing_deg + 360
        ) % 360


class MahalanobisClearance(Clearance):
    """Anti-collision using the exact Mahalanobis k-sigma boundary of the
    combined (relative-position) uncertainty ellipsoid, rather than the
    pedal-curve support-function approximation used by the ISCWSA separation
    rule (:class:`IscwsaClearance`).

    Subclasses the lightweight :class:`Clearance` base (NOT IscwsaClearance) so
    it does not pay for the pedal-curve separation-factor minimisation it does
    not use; it needs only the reference/offset surveys, their covariances and
    hole radii.

    The separation rule measures the combined ellipsoid's extent toward the
    offset with its support function ``sqrt(uT.Sigma.u)`` (the tangent
    distance), which always over-states the ellipsoid's reach in an off-axis
    direction and so is conservative. This class instead uses the true
    ellipsoid-surface distance — the Mahalanobis distance, in the combined
    covariance metric, to the nearest point of the hole:

        SF = min over both curves, and over every b with |b| <= R, of
                 sqrt((d - b)T (Sigma_ref + Sigma_off + sigma_pa^2 I)^-1 (d - b)) / k

    where ``d`` is the centre-to-centre vector, ``R`` the combined hole radii
    plus the surface margin ``Sm``, and ``sigma_pa^2 I`` is the isotropic
    project-ahead floor (mirroring the separation rule's ``sigma_pa`` term),
    which keeps the metric finite where a survey covariance is degenerate.
    The minimum is found over both wells by broadphase (all-pairs at the
    surveys' own stations) plus a continuous narrowphase refinement, so the
    worst point between stations is captured without an externally imposed
    step. ``SF < 1`` means the k-sigma combined ellipsoid reaches the hole
    (collision). Between the axes of the ellipsoid it touches the hole to one
    side of the line between the centres, so the radii cannot be taken off
    along that line: up to 0.31.2 they were, which read too high, most where
    the holes are large beside the uncertainty. It is a k-sigma *geometric boundary* method (not a
    probability of collision), fast and analytic — no mesh or collision
    library required.

    This is the Mahalanobis distance of Brooks (SPE-116155, 2008; after
    Alfano's satellite-conjunction work); see `papers/anti-collision-
    conservatism.md` for the derivation, validation and references (its figures
    take the radii off along the line between the centres). If you use
    this method, please cite welleng (doi:10.5281/zenodo.20968887) and that
    paper. Author: Jonathan Corcutt, Corcutt Beheer B.V.
    (ORCID 0009-0008-1953-7760).

    Parameters
    ----------
    reference, offset : welleng.survey.Survey
        The two wells (with an error model so ``cov_nev`` is populated).
    k : float, default 3.5
        Confidence multiple (inherited from :class:`Clearance`).
    Sm : float, default 0.3
        Surface margin, m (inherited).
    sigma_pa : float, default 0.5
        Isotropic project-ahead floor, m (inherited). ``sigma_pa > 0``
        guarantees a positive-definite combined covariance; set ``0`` for the
        pure combined-ellipsoid metric (e.g. when reproducing Brooks).
    kop_depth : float, default -inf
        Kick-off depth below which to scan (inherited; for sidetracks).
    n_candidates : int, default 8
        Number of globally-lowest broadphase stations polished by the
        narrowphase, IN ADDITION to every local minimum of the broadphase
        profile (so a sharp crossing is refined whatever its rank) and every
        separate approach of the two wells between their stations, which are
        searched whatever this value is.
    tol : float, default 1e-3
        Narrowphase convergence tolerance on the curve parameter (measured
        depth), m. Each candidate is refined across its neighbouring
        stations and, separately, along each station edge (one well held at
        a station): the separation factor has a kink at a station, and the
        minimum can lie on it.

    Attributes
    ----------
    sf : numpy.ndarray
        Separation factor at each reference station; ``min(sf) < 1`` is a
        collision.
    min_sf : float
        The governing (minimum) separation factor over all stations. It is 0
        for a sidetrack against the well it leaves, as they share a hole at
        the kick-off.
    min_sf_apart : float
        The least separation factor once the wells have left the hole they
        start in together: read this for how close a sidetrack passes further
        down. Equal to ``min_sf`` for wells that share no hole.
    """

    def __init__(self, *args, n_candidates=8, tol=1e-3, **kwargs):
        self._n_candidates = n_candidates       # broadphase seeds to polish
        self._tol = tol                         # narrowphase convergence (curve param)
        self._min_sf_apart = None
        super().__init__(*args, **kwargs)
        self.sf = self._mahalanobis_sf()

    @property
    def min_sf(self):
        """The governing (minimum) separation factor; ``< 1`` is a collision.

        0 where the wells share a hole, so for a sidetrack it says nothing of
        a pass further down: see :attr:`min_sf_apart`."""
        return float(np.nanmin(self.sf))

    @property
    def min_sf_apart(self):
        """The least separation factor once the wells have left the hole they
        start in together; ``< 1`` is a collision.

        The wells share a hole where one of them starts inside the hole of the
        other (a sidetrack at its kick-off, or two wells from one trunk). From
        there the factor climbs from 0 as they part. The climb ends where the
        factor first falls by more than 0.001 (0.1 % above 1). It is no pass,
        so the value is the least of the factor's minima along the reference
        after it (or before it, on the part of the reference above the
        kick-off), and of the factor at the reference's own ends. Where the
        factor only climbs, it is the one at the end of the reference. An
        overlap anywhere else still gives 0.

        Equal to :attr:`min_sf` for wells that share no hole.
        """
        if self._min_sf_apart is None:
            self._min_sf_apart = self._apart()
        return self._min_sf_apart

    def _apart(self):
        """Value of :attr:`min_sf_apart`."""
        ref, off = self._curve(self.ref), self._curve(self.offset)
        Rmd, Rp, _, Rr, _ = ref
        Omd, Op, Oc, Ro, _ = off
        if len(Rmd) < 2 or len(Omd) < 2:
            return self.min_sf
        to_offset, to_ref = self._nearest(self.offset), self._nearest(self.ref)

        # where on the reference the wells start in one hole
        shared = []
        gap, leg, q = to_offset(Rp[0])
        if gap <= max(Rr[0], self._at(off, q)[2], 0.01):
            shared.append(float(Rmd[0]))
        gap, leg, r = to_ref(Op[0])
        if gap <= max(Ro[0], self._at(ref, r)[2], 0.01):
            shared.append(float(r))
        if not shared:
            return self.min_sf

        @lru_cache(maxsize=None)
        def least_at(r):
            """The least factor at reference MD ``r`` over the whole offset."""
            point = self._at(ref, r)

            def at_offset(q):
                """The factor against the offset's point at MD ``q``."""
                return self._sf_point(*point, *self._at(off, q))

            def searched(lo, hi):
                """The least factor between two MDs of the offset."""
                return float(optimize.minimize_scalar(
                    at_offset, bounds=(lo, hi), method="bounded",
                    options={"xatol": self._tol}).fun)

            # the valley beside the closest point: out each way until it rises
            _, _, q = to_offset(point[0])
            best, ends = at_offset(q), []
            for way, limit in ((-1.0, Omd[0]), (1.0, Omd[-1])):
                x, v, step = q, best, 0.5
                while x != limit:
                    x = max(x - step, limit) if way < 0 else min(x + step, limit)
                    last, v, step = v, at_offset(x), 2.0 * step
                    if v > last:
                        break
                ends.append(x)
            if best > 0.0:
                best = min(best, searched(*ends))
            # and the legs beside the best station, which can lie elsewhere
            row = self._sf_row(*point, Op, Oc, Ro)
            j = int(np.argmin(row))
            best = min(best, float(row[j]))
            for n in (j - 1, j):
                if best > 0.0 and 0 <= n < len(Omd) - 1 and not (
                        ends[0] <= Omd[n] and Omd[n + 1] <= ends[1]):
                    best = min(best, searched(Omd[n], Omd[n + 1]))
            return best

        r_points = self._pieces(ref)[0]
        o_points = self._pieces(off)[0]
        o_beside = np.array([to_ref(self._position(off, q))[2] for q in o_points])

        @lru_cache(maxsize=None)
        def reaches(k):
            """Reference MDs at which the offset's least point comes to, and
            leaves, its point ``k`` (a station, or the end of a piece): the
            factor's slope changes there. Each is the root of the slope along
            the offset on one side of the point, which falls through 0."""
            q, out = float(o_points[k]), []
            for near, far in ((-0.01, -0.02), (0.01, 0.02)):
                if not (Omd[0] <= q + far <= Omd[-1]):
                    continue

                def slope(r):
                    """Slope of the factor along the offset beside ``q``."""
                    point = self._at(ref, float(np.clip(r, Rmd[0], Rmd[-1])))
                    return (self._sf_point(*point, *self._at(off, q + far))
                            - self._sf_point(*point, *self._at(off, q + near))
                            ) / (far - near)

                a = b = float(o_beside[k])
                step = 1.0
                while slope(a) <= 0.0 and a > Rmd[0]:
                    a, step = a - step, 2.0 * step
                step = 1.0
                while slope(b) >= 0.0 and b < Rmd[-1]:
                    b, step = b + step, 2.0 * step
                if slope(a) > 0.0 > slope(b):
                    out.append(float(optimize.brentq(slope, a, b, xtol=self._tol)))
            return out

        def closest_and_furthest(a, b):
            """Reference MDs inside ``a`` to ``b`` where the scaled distance
            between the wells turns, both wells being single arcs of little
            turn there, and the most the factor can change on the way from one
            of them to the other.

            The vector from one to the other is then a quadratic in MD, set by
            its values at the ends and the middle. In coordinates scaled by the
            covariance at the middle, and with the part along the offset left
            out (the offset's point is free to move), its squared length is a
            quartic: the turning points are the real roots of a cubic."""
            d, size = [], []
            for r in (a, 0.5 * (a + b), b):
                p, cr, _ = self._at(ref, r)
                _, _, q = to_offset(p)
                po, co, _ = self._at(off, q)
                d.append(po - p)
                if len(d) == 2:
                    S = cr + co
                    along = (self._position(off, min(q + 0.5, Omd[-1]))
                             - self._position(off, max(q - 0.5, Omd[0])))
                size.append(np.trace(cr + co))
            floor = max(self.sigma_pa ** 2, 1e-9 * np.trace(S), 1e-12)
            root = np.linalg.cholesky(S + floor * np.eye(3))
            w = np.linalg.solve(root, np.array(d).T)
            t = np.linalg.solve(root, along)
            t = t / norm(t)
            w = w - np.outer(t, t @ w)
            # through the three points, x from -1 to 1
            c2, c1, c0 = 0.5 * (w[:, 0] + w[:, 2]) - w[:, 1], 0.5 * (
                w[:, 2] - w[:, 0]), w[:, 1]
            x = np.roots([2.0 * c2 @ c2, 3.0 * c1 @ c2,
                          c1 @ c1 + 2.0 * c0 @ c2, c0 @ c1])
            x = np.sort(x[np.abs(x.imag) < 1e-6].real)
            # the way the vector goes (its speed is highest at an end), and the
            # growth of the uncertainty over the interval
            way = 2.0 * max(norm(c1 - 2.0 * c2), norm(c1 + 2.0 * c2)) / self.k
            most = way + norm(w, axis=0).max() / self.k * (
                max(size) - min(size)) / (min(size) + 3.0 * floor)
            return ([float(0.5 * (a + b + v * (b - a))) for v in x
                     if -1.0 < v < 1.0], most)

        def turns(a, b):
            """Reference MDs inside ``a`` to ``b`` where the factor turns: the
            stationary points of the polynomial through nine Chebyshev points.
            It is taken if the one through three of them gives the other six to
            a tenth of :attr:`_LEAST_FALL`, or its own last terms are as small;
            the interval is halved otherwise."""
            x = np.cos(np.pi * (np.arange(9) + 0.5) / 9.0)
            y = np.array([least_at(float(0.5 * (a + b + v * (b - a)))) for v in x])
            least = 0.1 * self._LEAST_FALL * max(1.0, y.min())
            fit = np.polynomial.Chebyshev.fit(x, y, 8, domain=[-1, 1])
            rough = np.polynomial.Chebyshev.fit(x[1::3], y[1::3], 2, domain=[-1, 1])
            if (np.abs(fit.coef[-3:]).sum() <= least
                    or np.abs(rough(x) - y).max() <= least):
                v = fit.deriv().roots()
                v = np.sort(v[np.abs(v.imag) < 1e-9].real)
                return [float(0.5 * (a + b + u * (b - a))) for u in v if -1.0 < u < 1.0]
            if b - a < 1.0:
                return []
            mid = 0.5 * (a + b)
            return turns(a, mid) + [mid] + turns(mid, b)

        def turning_points(lo, hi):
            """Reference MDs from ``lo`` to ``hi`` (one leg), ends included,
            between which the factor only rises or only falls, or stays above
            ``known``."""
            beside = np.flatnonzero((o_beside >= 2.0 * lo - hi)
                                    & (o_beside <= 2.0 * hi - lo))
            breaks = np.unique([*r_points, *(r for k in beside for r in reaches(k))])
            ends = [lo, *breaks[(breaks > lo) & (breaks < hi)].tolist(), hi]
            out = [lo]
            for a, b in zip(ends[:-1], ends[1:]):
                inside, most = closest_and_furthest(a, b)
                parts = [a, *inside, b]
                if min(least_at(r) for r in parts) - most <= known:
                    for u, v in zip(parts[:-1], parts[1:]):
                        if v - u > self._tol:
                            out += [*turns(u, v), v]
                else:
                    out += parts[1:]
            return out

        values = []

        def climb(start, legs):
            """Follow the factor along ``legs`` (one direction) from the shared
            hole at ``start`` up to its first top, and add what lies past it
            in that leg and the next to ``values``. Returns the legs left."""
            md, sf, past, more = [], [], None, 1
            legs = list(legs)
            while legs and more >= 0:
                n = legs.pop(0)
                lo, hi = float(Rmd[n]), float(Rmd[n + 1])
                lo, hi = (max(lo, start), hi) if down else (lo, min(hi, start))
                if not hi > lo:
                    continue
                points = turning_points(lo, hi)
                for r in points if down else points[::-1]:
                    if md and r == md[-1]:
                        continue
                    md.append(r)
                    sf.append(least_at(r))
                    if past is None and sf[-1] < max(sf) - self._LEAST_FALL * max(1.0, max(sf)):
                        past = int(np.argmax(sf))
                if past is not None:
                    more -= 1
            if past is None:                    # it only climbs
                values.append(sf[-1] if sf else np.inf)
                return legs
            values.extend(sf[past:])
            for i in _local_minima(np.array(sf[past:])) + past:
                if i > past and sf[i] > 0.0:
                    lo, hi = sorted((md[i - 1], md[min(i + 1, len(md) - 1)]))
                    values.append(float(optimize.minimize_scalar(
                        least_at, bounds=(lo, hi), method="bounded",
                        options={"xatol": self._tol}).fun))
            return legs

        # A factor known to lie past the climb: the one at the end of the
        # reference, or at the stations past a fall. Nothing above it matters.
        left = []
        n = len(Rmd) - 1
        known = least_at(float(Rmd[-1]))
        first = int(np.clip(np.searchsorted(Rmd, max(shared), side="right") - 1, 0, n - 1))
        top = np.maximum.accumulate(self.sf[first:])
        fall = np.flatnonzero(
            self.sf[first:] < top - self._LEAST_FALL * np.maximum(1.0, top))
        if fall.size:
            known = min(known, self.sf[first + fall[0] + 1:].min(initial=np.inf))
        down = True
        left += climb(max(shared), range(first, n))
        down = False
        if min(shared) > Rmd[0]:
            first = int(np.clip(np.searchsorted(Rmd, min(shared), side="left") - 1, 0, n - 1))
            left += climb(min(shared), range(first, -1, -1))

        # Legs past both climbs: the stations' own values, searched between the
        # stations, hold every approach there.
        inside = np.zeros(n, dtype=bool)
        inside[left] = True
        for i in range(n + 1):
            if inside[max(i - 1, 0):i + 1].all():
                values.append(float(self.sf[i]))
        if inside.any():
            # sf leaves out the legs beside an approach well above its least,
            # which is 0 here
            for r, v in self._approach_minima(
                    ref, off, lambda x: self._sf_point(
                        *self._at(ref, x[0]), *self._at(off, x[1])), min(values)):
                if inside[int(np.clip(np.searchsorted(Rmd, r, side="right") - 1, 0, n - 1))]:
                    values.append(v)
            for i in (0, n):
                if inside[min(i, n - 1)]:
                    values.append(least_at(float(Rmd[i])))
        return float(min(values))

    #: least fall of the factor (relative above 1) that ends the climb out of a
    #: shared hole (:attr:`min_sf_apart`)
    _LEAST_FALL = 1e-3

    @staticmethod
    def _position(curve, q):
        """Position alone at curve parameter ``q`` (:meth:`_at` without the
        covariance, which a distance search does not need)."""
        md, _, _, _, survey = curve
        k = int(np.clip(np.searchsorted(md, q, side="right") - 1, 0, len(md) - 2))
        return _interpolate_pos_nev(survey, float(q - md[k]), k)

    @staticmethod
    def _nearest(survey):
        """A function of a point giving its Euclidean distance to the
        ``survey``'s path, the leg holding the closest point and its MD
        (closed form on each candidate leg)."""
        md, pos, _, _, _ = Clearance._curve(survey)
        inc = np.asarray(survey.inc_rad, float)
        azi = np.asarray(survey.azi_grid_rad, float)
        tan = np.column_stack([np.sin(inc) * np.cos(azi),
                               np.sin(inc) * np.sin(azi), np.cos(inc)])
        spheres = _leg_spheres(pos, md)

        def nearest(p):
            """``(distance, leg, MD)`` of the path's closest point to ``p``."""
            best = (np.inf, -1, 0.0)
            for leg in _candidate_legs(pos, spheres, p):
                x = _closest_x_on_arc(pos[leg], tan[leg], tan[leg + 1],
                                      md[leg + 1] - md[leg],
                                      survey.dogleg[leg + 1], p)
                gap = float(norm(_interpolate_pos_nev(survey, float(x), leg) - p))
                best = min(best, (gap, leg, float(md[leg] + x)))
            return best
        return nearest

    def _mahalanobis_sf(self):
        # Minimum Mahalanobis distance between two uncertain parametric curves,
        # by broadphase + narrowphase — the analytic analogue of a mesh+fcl query
        # (the swept tube interpolates between stations; here the curve is
        # interpolated directly, with no externally imposed step).
        ref, off = self._curve(self.ref), self._curve(self.offset)
        Rmd, Rp, Rc, Rr, _ = ref
        Omd, Op, Oc, Ro, _ = off

        # BROADPHASE: all-pairs at the survey's OWN stations (geometry-derived
        # sampling). All pairs — not a Euclidean nearest-neighbour shortlist —
        # because the min-*Mahalanobis* offset need not be the Euclidean-nearest
        # one (SPE-187073 "limitation B").
        sf = np.empty(len(Rp))
        best_j = np.empty(len(Rp), dtype=int)
        for i in range(len(Rp)):
            row = self._sf_row(Rp[i], Rc[i], Rr[i], Op, Oc, Ro)
            best_j[i] = int(np.argmin(row))
            sf[i] = row[best_j[i]]
        if len(Rp) < 2 or len(Op) < 2:
            return sf

        # The offset's stations alone miss an approach far along a long leg
        # whose stations are both distant (a sparse offset). Each reference
        # station is also scored at the Euclidean closest point on every leg
        # that can hold it (_candidate_legs), and those legs are searched in
        # the narrowphase below.
        o_inc = np.asarray(self.offset.inc_rad, float)
        o_azi = np.asarray(self.offset.azi_grid_rad, float)
        o_tan = np.column_stack([np.sin(o_inc) * np.cos(o_azi),
                                 np.sin(o_inc) * np.sin(o_azi), np.cos(o_inc)])
        spheres = _leg_spheres(Op, Omd)
        pedal_legs = []
        for i in range(len(Rp)):
            found = {}
            for leg in _candidate_legs(Op, spheres, Rp[i]):
                x = _closest_x_on_arc(Op[leg], o_tan[leg], o_tan[leg + 1],
                                      Omd[leg + 1] - Omd[leg],
                                      self.offset.dogleg[leg + 1], Rp[i])
                q = Omd[leg] + x
                found[leg] = q
                sf[i] = min(sf[i], self._sf_point(Rp[i], Rc[i], Rr[i],
                                                  *self._at(off, q)))
            pedal_legs.append(found)

        # NARROWPHASE: continuous 2-D minimisation over the two curve parameters
        # from the broadphase candidates — the true minimum falls between
        # stations. Converges to a tolerance (no fixed step); each search is
        # bounded to the candidate's neighbouring segments.
        #
        # The SF surface is smooth inside each (reference leg, offset leg) cell
        # but has a kink across a station (the covariance's slope changes
        # there), and the minimum can sit ON that kink, where a search spanning
        # it stalls short. So besides the search across the station, each
        # station edge (one well held at a station, the other free along one
        # leg) is searched in one dimension and each cell on its own; the
        # least of them is kept, so adding them can only lower the result.
        #
        # Candidates = EVERY local minimum of the broadphase profile (each close
        # approach straddles a local minimum, so this catches a sharp crossing
        # whatever its rank) UNION the n_candidates globally-lowest stations
        # (belt-and-braces, and covers a minimum at the first/last station that
        # argrelmin omits).
        def objective(x):
            pr, cr, rr = self._at(ref, x[0])
            po, co, ro = self._at(off, x[1])
            return self._sf_point(pr, cr, rr, po, co, ro)

        local = set(np.atleast_1d(argrelmin(sf)[0]).tolist())
        local.update(int(x) for x in np.argsort(sf)[:int(min(self._n_candidates, len(sf)))])
        local.update((0, len(sf) - 1))      # endpoints argrelmin cannot flag

        def legs(md, i):
            """The legs either side of station ``i`` (one at an end)."""
            return [(md[a], md[a + 1]) for a in (i - 1, i) if 0 <= a < len(md) - 1]


        nearest_on_offset = self._nearest(self.offset)

        def from_approach(i, j):
            """Least SF from the Euclidean closest approach along each
            reference leg beside station ``i`` (bounded Brent of the
            closed-form distance to the offset). The SF minimum sits in a
            narrow valley around that approach, which a simplex started at the
            stations can stop short of; and on a sparse reference the approach
            can lie mid-leg, on offset legs far from station ``j``. The
            simplex starts at the approach and is bounded to the reference leg
            and to station ``j``'s legs, or to the approach's leg and its
            neighbours when it lies elsewhere."""
            best = np.inf
            for a in (i - 1, i):
                if not 0 <= a < len(Rmd) - 1:
                    continue
                rq = float(optimize.minimize_scalar(
                    lambda r: nearest_on_offset(self._position(ref, r))[0],
                    bounds=(Rmd[a], Rmd[a + 1]), method="bounded",
                    options={"xatol": self._tol}).x)
                _, oe, oq = nearest_on_offset(self._position(ref, rq))
                if oe in (j - 1, j):
                    o_lo, o_hi = Omd[max(j - 1, 0)], Omd[min(j + 1, len(Omd) - 1)]
                else:
                    o_lo, o_hi = Omd[max(oe - 1, 0)], Omd[min(oe + 2, len(Omd) - 1)]
                res = optimize.minimize(objective, x0=[rq, oq], method="Nelder-Mead",
                                        bounds=[(Rmd[a], Rmd[a + 1]), (o_lo, o_hi)],
                                        options={"xatol": self._tol, "fatol": 1e-7})
                best = min(best, float(res.fun))
            return best

        for i in sorted(local):
            j = best_j[i]
            ref_legs, off_legs = legs(Rmd, i), legs(Omd, j)
            bounds = [(Rmd[max(i - 1, 0)], Rmd[min(i + 1, len(Rmd) - 1)]),
                      (Omd[max(j - 1, 0)], Omd[min(j + 1, len(Omd) - 1)])]
            res = optimize.minimize(objective, x0=[Rmd[i], Omd[j]], method="Nelder-Mead",
                                    bounds=bounds,
                                    options={"xatol": self._tol, "fatol": 1e-7})
            best = min(sf[i], float(res.fun))   # across the station, as before
            for lo, hi in off_legs:             # reference held at station i
                res = optimize.minimize_scalar(
                    lambda q: self._sf_point(Rp[i], Rc[i], Rr[i], *self._at(off, q)),
                    bounds=(lo, hi), method="bounded", options={"xatol": self._tol})
                best = min(best, float(res.fun))
            for lo, hi in ref_legs:             # offset held at station j
                res = optimize.minimize_scalar(
                    lambda q: self._sf_point(*self._at(ref, q), Op[j], Oc[j], Ro[j]),
                    bounds=(lo, hi), method="bounded", options={"xatol": self._tol})
                best = min(best, float(res.fun))
            for leg, q0 in pedal_legs[i].items():   # other legs that can be closest
                if leg in (j - 1, j):
                    continue
                lo, hi = Omd[leg], Omd[leg + 1]
                res = optimize.minimize_scalar(
                    lambda q: self._sf_point(Rp[i], Rc[i], Rr[i], *self._at(off, q)),
                    bounds=(lo, hi), method="bounded", options={"xatol": self._tol})
                best = min(best, float(res.fun))
                res = optimize.minimize(objective, x0=[Rmd[i], q0], method="Nelder-Mead",
                                        bounds=[bounds[0], (lo, hi)],
                                        options={"xatol": self._tol, "fatol": 1e-7})
                best = min(best, float(res.fun))
            sf[i] = min(best, from_approach(i, j))

        # The searches above start at stations, so they miss an approach
        # inside a leg whose two stations both read higher than a station
        # elsewhere (a crossing mid-leg beside a long parallel run). Every
        # pair of legs is therefore compared as well, and each separate
        # approach searched.
        for i, v in self._leg_approaches(ref, off, objective, sf):
            sf[i] = min(sf[i], v)
        return sf

    def _leg_approaches(self, ref, off, objective, sf):
        """Separation-factor minima inside the reference legs that are below
        both stations of their leg, as ``(station, value)`` pairs, the station
        being the nearer end of the leg (:meth:`_approach_minima`)."""
        Rmd = ref[0]
        found = []
        for r, v in self._approach_minima(ref, off, objective, np.nanmin(sf)):
            i = int(np.clip(np.searchsorted(Rmd, r, side="right") - 1, 0, len(Rmd) - 2))
            if v < min(sf[i], sf[i + 1]):
                found.append((i if r - Rmd[i] <= Rmd[i + 1] - r else i + 1, v))
        return found

    def _approach_minima(self, ref, off, objective, least):
        """Separation-factor minima over the two wells, as ``(reference MD,
        value)`` pairs, one for each separate approach.

        Each near-straight piece of the reference is compared with every
        piece of the offset (:meth:`_pieces`). In coordinates scaled by the
        inverse root of the pair's combined covariance the Mahalanobis
        distance is a Euclidean one, so the least-factor points of the two
        pieces are those of two straight segments, in closed form
        (:func:`_closest_on_chords`). A pair whose factor there is no higher
        than any neighbouring pair's is a separate approach, however narrow it
        is and whatever lies elsewhere, and is refined on the true curves.

        The slope changes at a station, so where an approach is near one the
        legs on each side can have a minimum of their own. The lowest pair in
        each neighbouring pair of legs is therefore refined too, unless it
        reads higher by more than the estimate can be out: a quarter of the
        scaled distance between the centres, as it takes one covariance for
        each pair. An approach that reads higher than the lowest (``least``)
        by more than that is refined alone.
        """
        Rmd, _, _, Rr, _ = ref
        Omd, _, _, Ro, _ = off
        rq, rp, rc, rleg = self._pieces(ref)
        oq, op, oc, oleg = self._pieces(off)
        o_mid = 0.5 * (oc[:-1] + oc[1:])
        est = np.empty((len(rleg), len(oleg)))
        slack = np.empty(est.shape)
        start = np.empty(est.shape + (2,))
        for a in range(len(rleg)):
            S = 0.5 * (rc[a] + rc[a + 1]) + o_mid
            # a floor for a covariance with no variance in some direction
            floor = max(self.sigma_pa ** 2, 1e-9 * np.trace(S, axis1=1, axis2=2).max(), 1e-12)
            root = np.linalg.cholesky(S + floor * np.eye(3))
            seen = np.linalg.solve(root, np.stack(
                [np.broadcast_to(rp[a], op[1:].shape) - op[:-1],
                 np.broadcast_to(rp[a + 1], op[1:].shape) - op[:-1],
                 op[1:] - op[:-1]], axis=-1))
            s, t = _closest_on_chords(seen[..., 0], seen[..., 1],
                                      np.zeros_like(op[1:]), seen[..., 2])
            slack[a] = 0.25 / self.k * norm(
                seen[..., 0] + s[:, None] * (seen[..., 1] - seen[..., 0])
                - t[:, None] * seen[..., 2], axis=1)
            est[a] = self._sf_row(
                rp[a] + s[:, None] * (rp[a + 1] - rp[a]),
                rc[a] + s[:, None, None] * (rc[a + 1] - rc[a]), Rr[rleg[a]],
                op[:-1] + t[:, None] * (op[1:] - op[:-1]),
                oc[:-1] + t[:, None, None] * (oc[1:] - oc[:-1]), Ro[oleg])
            start[a, :, 0] = rq[a] + s * (rq[a + 1] - rq[a])
            start[a, :, 1] = oq[:-1] + t * np.diff(oq)

        # a pair no higher than its eight neighbours; of equal ones, the first
        wide = np.pad(est, 1, constant_values=np.inf)
        lowest = np.isfinite(est)
        for da in (-1, 0, 1):
            for db in (-1, 0, 1):
                if (da, db) == (0, 0):
                    continue
                near = wide[1 + da:wide.shape[0] - 1 + da, 1 + db:wide.shape[1] - 1 + db]
                lowest &= est < near if (da, db) < (0, 0) else est <= near
        seeds = {}
        for a, b in np.argwhere(lowest):
            seeds[a, b] = None
            if est[a, b] - slack[a, b] > least:
                continue
            for m in (rleg[a] - 1, rleg[a], rleg[a] + 1):
                for n in (oleg[b] - 1, oleg[b], oleg[b] + 1):
                    rows, cols = np.flatnonzero(rleg == m), np.flatnonzero(oleg == n)
                    if (m, n) == (rleg[a], oleg[b]) or not (rows.size and cols.size):
                        continue
                    part = est[np.ix_(rows, cols)]
                    u, v = np.unravel_index(np.argmin(part), part.shape)
                    if part[u, v] <= est[a, b] + slack[a, b]:
                        seeds[rows[u], cols[v]] = None
        found = []
        for a, b in seeds:
            found.append(self._descend(
                objective, start[a, b], rleg[a], oleg[b], Rmd, Omd))
        return found

    def _descend(self, objective, x0, i, j, Rmd, Omd):
        """Least value of ``objective`` reached from ``x0`` in reference leg
        ``i`` and offset leg ``j``, with the reference MD it is at.

        Within one pair of legs the separation factor is smooth, and a bounded
        quasi-Newton search (L-BFGS-B) is used: where the wells run side by
        side the minimum lies in a long narrow valley, on which a simplex
        stops short. The slope changes at a station, so a search that ends at
        one goes on in the legs beyond it, as long as the value falls."""
        def beyond(q, md, k):
            """Leg ``k``, and the leg past the station ``q`` is at, if any."""
            if q - md[k] <= self._tol and k > 0:
                return (k, k - 1)
            if md[k + 1] - q <= self._tol and k < len(md) - 2:
                return (k, k + 1)
            return (k,)

        x, best = np.asarray(x0, float), float(objective(x0))
        todo, done = [(i, j)], set()
        while todo and best > 0.0:
            i, j = todo.pop(0)
            done.add((i, j))
            res = optimize.minimize(
                objective, x0=x, method="L-BFGS-B",
                bounds=[(Rmd[i], Rmd[i + 1]), (Omd[j], Omd[j + 1])],
                options={"eps": 1e-5, "ftol": 1e-10, "gtol": 1e-7})
            if len(done) > 1 and not res.fun < best:
                continue
            if res.fun < best:
                x, best = res.x, float(res.fun)
            todo = [(m, n) for m in beyond(x[0], Rmd, i) for n in beyond(x[1], Omd, j)
                    if (m, n) not in done]
        return float(x[0]), best


class MeshClearance(Clearance):
    """
    Class to calculate the clearance between two well bores using a novel
    mesh clearance method. This method is experimental and was developed
    to provide a fast method for determining if well bores are potentially
    colliding.

    This class requires that `trimesh` is installed along with
    `python-fcl`.

    Parameters
    ----------
    n_verts : int
        The number of points (vertices) used to generate the uncertainty
        ellipses which are used to generate a `trimesh` representation of
        the well bores. The default is 12 which is a good balance between
        accuracy and speed.
    sigma : float
        The required/desired sigma value representation of the generated
        mesh. The default value of 2.445 represents about 98.5% confidence
        of the well bore being located within the volume of the generated
        mesh.

    Methods
    -------
    get_lines()
        Generate line data for visualizing clearance between wells.
    """
    def __init__(
        self,
        *clearance_args,
        n_verts: int = 12,
        sigma: float = 2.445,
        return_data: bool = True,
        return_meshes: bool = False,
        polygon_fit: str = "circumscribed",
        **clearance_kwargs
    ):
        super().__init__(*clearance_args, **clearance_kwargs)

        assert MESH_MODE, "ImportError: try pip install welleng[all]"
        self.n_verts = n_verts
        self.sigma = sigma
        # circumscribed (default) so the mesh never under-represents the
        # uncertainty ellipsoid for the given sigma (see WellMesh.polygon_fit).
        self.polygon_fit = polygon_fit
        self.Rr = self.ref.radius
        self.Ro = self.offset.radius

        # if you're only interesting in a binary "go/no-go" decision
        # then you can forfeit the expensive ISCWSA calculations by
        # setting return_data to False.
        self.return_data = return_data
        self.collision = []

        if self.return_data:
            self.distance_cc = []
            self.distance = []
            self.off_index = []
            self.sf = []
            self.nev = []
            self.hoz_bearing_deg = []
            self.ref_pcr = []
            self.off_pcr = []
            self.calc_hole = []
            self.ref_md = []
            self.off_md = []

        self.return_meshes = return_meshes
        if self.return_meshes:
            self.meshes = []

        # generate mesh for offset well
        self.off_mesh = to_trimesh(self._get_mesh(self.offset, offset=True))

        # make a CollisionManager object and add the offset well mesh
        self.cm = trimesh.collision.CollisionManager()

        self.cm.add_object("offset", self.off_mesh)

        self._process_well()

    def get_lines(self):
        """
        Extracts the closest points between wells for each survey section.
        """
        points = [
            list(d[2]._points.values())
            for d in self.distance
        ]

        start_points = []
        end_points = []

        [(start_points.append(p[0]), end_points.append(p[1])) for p in points]

        return np.array([
            np.vstack(start_points).tolist(),
            np.vstack(end_points).tolist()
        ])

    def _get_mesh(self, survey, offset=False):
        """
        Generates a mesh object from the survey object.
        """
        if offset:
            Sm = self.Sm
        else:
            Sm = 0.0

        mesh = WellMesh(
            survey=survey,
            n_verts=self.n_verts,
            sigma=self.sigma,
            Sm=Sm,
            polygon_fit=self.polygon_fit,
        )

        return mesh

    def _process_well(self):
        """
        Iterates through the reference well survey, determining for
        each section whether a collision has occurred with the offset
        well and optionally calculates separation data.
        """
        ref = self.ref
        off = self.offset
        off_nevs = self.offset_nevs

        for i in range(len(ref.md) - 1):
            # slice a well section and create section survey
            s = slice_survey(ref, i, i + 2)

            # generate a mesh for the section slice
            m = to_trimesh(self._get_mesh(s))

            # see if there's a collision
            collision = self.cm.in_collision_single(
                m, return_names=self.return_data, return_data=self.return_data
            )

            if self.return_data:
                distance = self.cm.min_distance_single(
                    m, return_name=True, return_data=True
                )
                closest_point_reference = distance[2].point("__external")
                name_offset_absolute = distance[1]
                closest_point_offset = distance[2].point(name_offset_absolute)

                ref_nev = self._get_closest_nev(s, closest_point_reference)
                ref_md = ref.md[i] + ref_nev[1].x[0]

                # find the closest point on the well trajectory to the closest
                # points on the mesh surface
                off_index = KDTree(off_nevs).query(closest_point_offset)[1]
                if off_index < len(off.md) - 1:
                    s = slice_survey(off, off_index)
                    off_nev_1 = self._get_closest_nev(s, closest_point_offset)
                else:
                    off_nev_1 = False

                if off_index > 0:
                    s = slice_survey(off, off_index - 1)
                    off_nev_0 = self._get_closest_nev(s, closest_point_offset)
                else:
                    off_nev_0 = False

                if off_nev_0 and off_nev_1:
                    if off_nev_0[1].fun < off_nev_1[1].fun:
                        off_nev = off_nev_0
                        off_md = off.md[off_index-1] + off_nev_0[1].x[0]
                    else:
                        off_nev = off_nev_1
                        off_md = off.md[off_index] + off_nev_1[1].x[0]
                elif off_nev_0:
                    off_nev = off_nev_0
                    off_md = off.md[off_index-1] + off_nev_0[1].x[0]
                else:
                    off_nev = off_nev_1
                    off_md = off.md[off_index] + off_nev_1[1].x[0]

                vec = off_nev[0] - ref_nev[0]
                distance_cc = norm(vec)
                hoz_bearing_deg = (
                    np.degrees(np.arctan2(vec[1], vec[0])) + 360
                ) % 360

                if collision[0] is True:
                    depth = norm(
                        closest_point_offset - closest_point_reference
                    )
                    # prevent divide by zero
                    if distance_cc != 0 and depth != 0:
                        sf = distance_cc / (distance_cc + depth)
                    else:
                        sf = 0
                else:
                    denom = distance_cc - distance[0]
                    sf = distance_cc / denom if denom != 0 else np.inf

                # data for ISCWSA method comparison
                self.off_index.append(off_index)
                self.distance.append(distance)
                self.distance_cc.append(distance_cc)
                self.sf.append(round(sf, 2))
                self.nev.append((ref_nev, off_nev))
                self.hoz_bearing_deg.append(hoz_bearing_deg)
                self.ref_pcr.append(
                    (ref_nev[1].fun - self.sigma_pa / 2 - self.Rr[i])
                    / self.sigma
                )
                self.off_pcr.append(
                    (
                        off_nev[1].fun - self.sigma_pa / 2
                        - self.Ro[off_index] - self.Sm
                    ) / self.sigma
                )
                self.calc_hole.append(ref.radius[i] + off.radius[off_index])
                self.ref_md.append(ref_md)
                self.off_md.append(off_md)

            if self.return_meshes:
                self.meshes.append(m)

            # else:
            self.collision.append(collision)

    def _get_closest_nev(self, survey, pos):
        """Closest point to ``pos`` on the first leg of ``survey``.

        The leg is a circular arc, so the closest point is closed-form
        (:func:`_closest_x_on_arc`) rather than searched for. Returns
        ``(nev, result)``: the point's NEV position and a
        :class:`scipy.optimize.OptimizeResult` with ``x[0]`` the distance
        along the leg from its first station and ``fun`` the distance from
        ``pos``.
        """
        inc = np.asarray(survey.inc_rad[:2], float)
        azi = np.asarray(survey.azi_grid_rad[:2], float)
        tan = np.column_stack([
            np.sin(inc) * np.cos(azi), np.sin(inc) * np.sin(azi), np.cos(inc)
        ])
        p0 = np.array([survey.n[0], survey.e[0], survey.tvd[0]], float)
        x = _closest_x_on_arc(p0, tan[0], tan[1], survey.md[1] - survey.md[0],
                              survey.dogleg[1], pos)
        nev = _interpolate_pos_nev(survey, x, 0)
        return nev, optimize.OptimizeResult(
            x=np.array([x]), fun=float(norm(nev - pos)))


def get_ref_sigma(sigma1, sigma2, sigma3, kop_index):
    sigma = np.column_stack([sigma1, sigma2, sigma3])
    sigma_diff = np.diff(sigma, axis=0)

    sigma_above = np.cumsum(sigma_diff[:kop_index][::-1], axis=0)[::-1]
    sigma_below = np.cumsum(sigma_diff[kop_index:], axis=0)

    sigma_new = np.vstack((sigma_above, np.array([0, 0, 0]), sigma_below))

    return sigma_new


def combined_cov_mesh(
    survey, other, k=2.445, n_verts=12, Sm=0.0, polygon_fit="circumscribed"
):
    """Build a trimesh of ``survey``'s uncertainty tube carrying the COMBINED
    relative-position covariance ``Sigma_survey + Sigma_other``.

    A collision check between two uncertain wells should use the combined
    (relative-position) uncertainty ``Sigma_ref + Sigma_off`` (the variance of
    ``P_off - P_ref``), which a single ellipsoid represents exactly. Building a
    separate k-sigma mesh for each well and testing surface overlap instead
    sums their extents *linearly* (``k(sigma_ref + sigma_off)``) rather than in
    quadrature (``k*sqrt(sigma_ref^2 + sigma_off^2)``), which over-states the
    required standoff by up to sqrt(2) (symmetric case) and raises false
    collision alarms.

    This builds ONE mesh — ``survey`` inflated by the combined covariance and
    the combined hole radii (``survey.radius + other.radius + Sm``) — intended
    to be tested against the *centreline* of ``other`` (e.g. via
    ``mesh.contains(other.pos_nev)`` or a ``trimesh`` ``CollisionManager``
    against a zero-uncertainty tube). It is the mesh/visualisation counterpart
    of :class:`MahalanobisClearance` and is *consistent* with it (same RSS
    combined covariance), but **not numerically identical**: it omits the
    project-ahead floor ``sigma_pa``, maps ``other``'s covariance by nearest
    Euclidean station, and discretises the surface into ``n_verts`` facets. For
    the exact pairwise separation factor use :class:`MahalanobisClearance`;
    use this where a triangulated surface is needed (visualisation or a
    multi-well collision-manager scene).

    Parameters
    ----------
    survey, other : welleng.survey.Survey
        The two wells. ``other``'s covariance and hole radius are mapped onto
        ``survey`` by nearest position and folded into the returned mesh.
    k : float
        The sigma multiple defining the uncertainty surface (default 2.445).
    n_verts, polygon_fit, Sm
        Passed through to :class:`welleng.mesh.WellMesh` (``polygon_fit``
        defaults to "circumscribed" so the polygon never under-counts the
        ellipse).

    Returns
    -------
    trimesh.Trimesh
        ``survey``'s combined-covariance uncertainty tube.

    Notes
    -----
    The combination is pairwise (it depends on ``other``), so a candidate
    checked against N offsets needs N combined meshes; the other well is taken
    as a deterministic centreline.
    """
    # map other's covariance + hole radius onto each survey station (nearest).
    # Use the authoritative n/e/tvd positions (as WellMesh does for its
    # vertices), not survey.pos_nev which can diverge from them.
    _check_psd(survey.cov_nev, "survey.cov_nev")
    _check_psd(other.cov_nev, "other.cov_nev")
    survey_nev = np.column_stack([survey.n, survey.e, survey.tvd])
    other_nev = np.column_stack([other.n, other.e, other.tvd])
    idx = KDTree(other_nev).query(survey_nev)[1]
    combined = deepcopy(survey)
    combined.cov_nev = survey.cov_nev + other.cov_nev[idx]
    combined.cov_hla = NEV_to_HLA(survey.survey_rad, combined.cov_nev)
    combined.radius = survey.radius + other.radius[idx] + Sm

    mesh = WellMesh(
        combined, n_verts=n_verts, sigma=k, Sm=0.0, polygon_fit=polygon_fit,
    )
    return to_trimesh(mesh)
