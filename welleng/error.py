"""ISCWSA error models for computing wellbore positional uncertainty.

The ``"ISCWSA MWD Rev5"`` string remains a selectable error model, but is now
a deprecated alias for the Rev 5.11 compliant implementation (`"ISCWSA MWD
Rev5.11"`). As of welleng 0.10.0 the Rev5 YAML and weight functions were
corrected against the ISCWSA Rev 5.11 example workbooks, so users who
previously selected ``"ISCWSA MWD Rev5"`` will get slightly different (and
correct) covariance output. ``"ISCWSA MWD Rev4"`` is unchanged.
"""

import os
import re
import warnings

import numpy as np
import yaml
from .errors.tool_errors import ToolError
from .utils import cov_from_vec


# Mapping of deprecated error-model strings → the canonical replacement.
# Passing the deprecated name still works but emits a ``DeprecationWarning``.
_DEPRECATED_ERROR_MODEL_ALIASES = {
    "ISCWSA MWD Rev5": "ISCWSA MWD Rev5.11",
}

# TODO: there's likely an issue with TVD versus TVDSS that
# needs to be resolved. This model assumes TVD relative to
# rig floor, but often a TVDSS is provided instead (with a
# negative value for rig floor elevation).

ACCURACY = 1e-4
PATH = os.path.dirname(__file__)
TOOL_INDEX_FILENAME = os.path.join(
    '', *[PATH, 'errors', 'tool_index.yaml']
)


def get_tool_index():
    """Load the tool error model index from the bundled YAML file.

    Returns
    -------
    dict
        Mapping of tool model names to their configuration parameters.
    """
    with open(TOOL_INDEX_FILENAME, 'r') as f:
        tool_index = yaml.safe_load(f)
    return tool_index


def get_error_models(tool_index=None):
    """Return a list of available error model short names.

    Parameters
    ----------
    tool_index : dict, optional
        Pre-loaded tool index dict. If None, loads from disk.

    Returns
    -------
    list of str
        Short names of all registered error models.
    """
    if tool_index is None:
        tool_index = get_tool_index()
    error_models = [
        v['Short Name']
        for _, v in tool_index.items()
    ]
    return error_models


TOOL_INDEX = get_tool_index()
ERROR_MODELS = get_error_models(TOOL_INDEX)


class ErrorModel():
    """
    A class to initiate the field parameters and error magnitudes
    for subsequent error calculations.

    Attributes
    ----------
    error_model : str
        Name of the error model used (e.g. ``'ISCWSA MWD Rev5.11'``, the
        current default; ``'ISCWSA MWD Rev4'`` for legacy Rev 4 behaviour).
    survey : welleng.survey.Survey
        The input Survey object.
    errors : welleng.errors.tool_errors.ToolError
        ToolError object containing per-source error magnitudes and
        covariance data.
    survey_rad : numpy.ndarray
        Array of (md, inc_rad, azi_true_rad) per station, shape (n, 3).
    drdp : numpy.ndarray
        Jacobian of position with respect to survey parameters (depth,
        inclination, azimuth) in NEV coordinates referenced to true north
        (the azimuths the weighting functions use).
    cov_NEVs : numpy.ndarray
        Summed covariance matrices in NEV coordinates per station, shape
        (n, 3, 3). Accessible via ``errors.cov_NEVs``. Every NEV error vector
        and covariance the model outputs (per source and summed, and
        :meth:`cov_nev_at`) is in the survey's position frame: north is grid
        north, the axes of ``Survey.n`` / ``Survey.e``, turned from true north
        by the header's grid convergence.
    """

    class Error:
        '''
        Standard components of a well bore survey error.
        '''
        def __init__(
            self,
            code,
            propagation,
            e_DIA,
            cov_DIA,
            e_NEV,
            e_NEV_star,
            sigma_e_NEV,
            cov_NEV
        ):
            """Initialize an Error with computed error vectors and covariances.

            Parameters
            ----------
            code : str
                The error source code identifier.
            propagation : str
                Propagation type ('systematic', 'random', 'global',
                or 'well').
            e_DIA : numpy.ndarray
                Error vectors in Depth-Inclination-Azimuth coordinates.
            cov_DIA : numpy.ndarray
                Covariance matrices in DIA coordinates.
            e_NEV : numpy.ndarray
                Error vectors in North-East-Vertical coordinates.
            e_NEV_star : numpy.ndarray
                Single-station NEV error vectors.
            sigma_e_NEV : numpy.ndarray
                Cumulative NEV error vectors.
            cov_NEV : numpy.ndarray
                Covariance matrices in NEV coordinates.
            """
            self.code = code
            self.propagation = propagation
            self.e_DIA = e_DIA
            self.cov_DIA = cov_DIA
            self.e_NEV = e_NEV
            self.e_NEV_star = e_NEV_star
            self.sigma_e_NEV = sigma_e_NEV
            self.cov_NEV = cov_NEV

    def __init__(
        self,
        survey,
        error_model="ISCWSA MWD Rev5.11",
    ):
        """Initialize the error model for a given survey.

        Parameters
        ----------
        survey : welleng.survey.Survey
            The survey to compute errors for.
        error_model : str or dict, optional
            Name of the error model to apply. Defaults to the Rev 5.11
            compliant ``"ISCWSA MWD Rev5.11"``. The legacy name
            ``"ISCWSA MWD Rev5"`` is accepted as a deprecated alias.
            Alternatively a prebuilt ISCWSA-JSON-shaped model dict — e.g.
            a COMPASS IPM imported from an EDM export by
            ``welleng.errors.edm_ipm`` — evaluated by the formula
            interpreter without any file resolution.
        """

        from .errors.tool_errors import ISCWSA_DEFINITION_CURRENT
        #: The ISCWSA Error Model Definition revision whose formulas were applied
        #: (``SurveyHeader.iscwsa_definition``), and whether a later revision
        #: supersedes it (the current one is ``ISCWSA_DEFINITION_CURRENT``).
        self.iscwsa_definition = getattr(
            survey.header, "iscwsa_definition", ISCWSA_DEFINITION_CURRENT
        )
        self.iscwsa_definition_superseded = (
            self.iscwsa_definition != ISCWSA_DEFINITION_CURRENT
        )

        if isinstance(error_model, dict):
            self.error_model = error_model.get(
                'metadata', {}
            ).get('short_name', 'custom-dict-model')
            self.survey = survey
            self.survey_rad = np.stack((
                self.survey.md,
                self.survey.inc_rad,
                self.survey.azi_true_rad
            ), axis=-1)
            self._iscwsa_surface_tieon = self._wants_surface_tieon(error_model)
            self._first_station_is_root = self._resolve_first_station_root()
            self._first_station_allowance = self._resolve_first_station_allowance()
            self.survey_drdp = self.survey_rad
            self.drdp = self._drdp(self.survey_drdp)
            self.drdp_sing = self._drdp_sing(self.survey_drdp)
            self._set_position_frame()
            self._validate_mag_reference(error_model)
            self.errors = ToolError(error=self, model=error_model)
            return

        if error_model in _DEPRECATED_ERROR_MODEL_ALIASES:
            replacement = _DEPRECATED_ERROR_MODEL_ALIASES[error_model]
            warnings.warn(
                f"error_model={error_model!r} is deprecated; use "
                f"{replacement!r} instead. From welleng 0.10.0 onward the "
                "Rev5 model is Rev 5.11 compliant, so this alias now "
                "produces Rev 5.11 results (different to pre-0.10.0 output).",
                DeprecationWarning,
                stacklevel=2,
            )
            error_model = replacement

        assert error_model in ERROR_MODELS, "Unrecognized error model"
        self.error_model = error_model
        self.survey = survey
        self._iscwsa_surface_tieon = self._wants_surface_tieon(error_model)
        self._first_station_is_root = self._resolve_first_station_root()
        self._first_station_allowance = self._resolve_first_station_allowance()

        self.survey_rad = np.stack((
            self.survey.md,
            self.survey.inc_rad,
            self.survey.azi_true_rad
        ), axis=-1)

        self.survey_drdp = self.survey_rad
        self.drdp = self._drdp(self.survey_drdp)
        self.drdp_sing = self._drdp_sing(self.survey_drdp)
        self._set_position_frame()

        # if self.error_model.split("_")[0] == "iscwsa":
        #     self.errors = iscwsaMwd(
        #         error=self,
        #         model=self.error_model
        #     )

        for k, v in TOOL_INDEX.items():
            if v['Short Name'] == self.error_model:
                model = k
                break

        self._validate_mag_reference(model)

        try:
            self.errors = ToolError(
                error=self,
                model=model
            )
        except FileNotFoundError:
            # JSON-only floating-rig variants share their base model's OWSG
            # prefix (e.g. GYRO-MWD_Fl.json carries model_id 'A019Gb'), so
            # the index key 'A019Gb_Fl' resolves no file. The JSON walk
            # matches metadata.short_name, so retry with the Short Name.
            self.errors = ToolError(
                error=self,
                model=self.error_model
            )

    def _validate_mag_reference(self, model) -> None:
        """Magnetic models need a real geomagnetic reference — refuse package
        defaults.

        Magnetic-compass models' weighting functions consume the header's
        ``b_total``/``dip``/``declination``; gyro models (OWSG ``A<nn>G*``,
        the GYRO short names, the SPE-90408 example model, and dict models
        whose ``metadata.tool_type`` says gyro / inclination-only) do not.
        Those values must be either user-provided or looked up for a
        user-provided location — the header's fallback values (or a lookup at
        the fallback location) are placeholders, not a geomagnetic reference,
        and would silently bias every magnetic term. Unclassified models are
        treated as magnetic (the strict direction). See
        ``SurveyHeader.mag_source``.
        """
        if isinstance(model, dict):
            tool_type = str(
                model.get('metadata', {}).get('tool_type', '')
            ).lower()
            is_gyro = tool_type in ('gyro', 'inclination_only')
        else:
            is_gyro = (
                re.match(r"^A\d+G", model) is not None
                or 'GYRO' in self.error_model.upper()
                or '90408' in model
            )
        if is_gyro:
            return
        sources = getattr(self.survey.header, 'mag_source', None)
        if sources is None:     # header predates provenance tracking
            return
        bad = sorted(f for f, s in sources.items() if s == 'default')
        if bad:
            raise ValueError(
                f"error_model {self.error_model!r} is a magnetic model but "
                f"the survey header's {', '.join(bad)} came from package "
                "defaults. Provide b_total, dip and declination on the "
                "SurveyHeader, or provide the well's latitude/longitude "
                "(+ survey_date) so they can be looked up from the BGS "
                "geomagnetic web service."
            )

    def _resolve_first_station_allowance(self):
        """Whether the first station's attitude error spans the whole first leg.

        The one decision for the slot allowance (ISCWSA §4.7.1.1): the header's
        ``first_station_allowance`` where it is set, else the model's own rule,
        a surface root under a Rev 5+ ISCWSA model. Read by ``_drdp``,
        ``_drdp_min_curve`` and the partial-leg interior covariance; the
        vertical-hole terms read the header through
        ``tool_errors._singular_first_station``.
        """
        override = getattr(self.survey.header, 'first_station_allowance', None)
        if override == "uncorrelated":
            return False      # carried uncorrelated, by ToolError._tie_station_cov
        if override is not None:
            return bool(override)
        return bool(self._first_station_is_root and self._iscwsa_surface_tieon)

    def _resolve_first_station_root(self):
        """Whether the first survey station is the well's own root/slot (fresh
        attitude + depth-reference uncertainty seeded there) as opposed to a
        tie-on carrying prior-surveyed uncertainty in externally.

        Governs BOTH the ISCWSA surface tie-on (§4.7.1.1 slot-attitude
        allowance) AND the station-0 depth-reference (DRFR) seed. Resolved from
        the header's explicit ``tie_on`` when set; otherwise inferred from the
        measured depth (``md[0] == 0`` -> root), which reproduces the
        conventional/reference covariance (a below-datum first station carries
        ~zero uncertainty).

        The explicit ``header.tie_on = False`` targets a SUBSEA well, whose slot
        is the wellhead at ``md != 0`` -- a root the depth inference mis-reads as
        a tie-on and so under-seeds. NOTE this is a PLACEHOLDER: it re-engages
        the surface-root seed at the wellhead as a first-order stand-in; a
        validated subsea wellhead-uncertainty model is future work (see the
        ``tie_on`` note on :class:`~welleng.survey.SurveyHeader`). The default
        (``None`` -> depth inference) matches the reference covariance and is
        unchanged.
        """
        tie = getattr(self.survey.header, 'tie_on', None)
        if tie is None:
            return bool(self.survey.md[0] == 0.0)
        return not bool(tie)

    @staticmethod
    def _wants_surface_tieon(error_model):
        """Whether the Rev5 surface tie-on (slot-attitude allowance, ISCWSA
        §4.7.1.1) applies to this model.

        It is an ISCWSA-MWD-STANDARD Rev5+ convention, and ONLY that:
        - **Rev4 and earlier** predate the slot allowance (Rev5 introduced it) --
          excluded.
        - **COMPASS IPM imports** carry their OWN tie-on (the ``tie_type`` rows /
          ``dinit``/``deltad`` intermediates, evaluated at the actual tie depth),
          so the ISCWSA doubling must NOT be stacked on top -- excluded.

        Keyed on model metadata (``framework`` + integer ``revision_number``),
        not a name-string suffix: an imported COMPASS tool is named by its vendor
        descriptor ("Magnetic, std, mag-corr"), which no ``rev`` match would
        catch. Note it never fires unless the survey is surface-rooted
        (``md[0] == 0``) anyway -- a tied-on survey (e.g. Volve, md[0] != 0)
        gets no doubling regardless.

        This is the model's own rule only. ``SurveyHeader.first_station_allowance``
        overrides it where set; :meth:`_resolve_first_station_allowance` is the
        one place the two are combined.
        """
        if isinstance(error_model, dict):
            meta = error_model.get('metadata', {})
            fw = str(meta.get('framework', '')).lower()
            rev = meta.get('revision_number')
            return fw.startswith('iscwsa') and (rev is None or rev >= 5)
        # registry string model: pre-Rev5 ISCWSA models predate the surface tie-on
        tok = str(error_model).lower().split()[-1]
        return tok not in ('rev0', 'rev1', 'rev2', 'rev3', 'rev4')

    def _set_position_frame(self):
        """The rotation from true-north NEV axes to the survey's position
        frame (grid north): azimuth grid = true - convergence, so a vector
        turns by -convergence about vertical. None when the convergence is
        zero, leaving every output bit-identical to the true-north form."""
        g = float(getattr(self.survey.header, "convergence", 0.0) or 0.0)
        self._grid_rotation = None if g == 0.0 else np.array([
            [np.cos(g), np.sin(g), 0.0],
            [-np.sin(g), np.cos(g), 0.0],
            [0.0, 0.0, 1.0],
        ])

    def _to_position_frame(self, a, cov=False):
        """NEV vectors ``(..., 3)`` (rows), or covariances ``(..., 3, 3)``
        with ``cov=True``, from true-north axes to the survey's position frame
        (:meth:`_set_position_frame`). The model computes in true north, the
        frame its weighting functions use (``_e_NEV`` and ``_e_NEV_star``
        return true north); every NEV quantity it outputs passes through here
        exactly once, stored vectors in :meth:`_generate_error`."""
        R = getattr(self, "_grid_rotation", None)
        if R is None or a is None:
            return a
        a = np.asarray(a, dtype=float)
        return R @ a @ R.T if cov else a @ R.T

    def _e_NEV(self, e_DIA):
        D, I, A = e_DIA.T
        arr = np.column_stack([
            (self.drdp[:, 0] + self.drdp[:, 9]) * D
            + (self.drdp[:, 3] + self.drdp[:, 12]) * I
            + (self.drdp[:, 6] + self.drdp[:, 15]) * A,

            (self.drdp[:, 1] + self.drdp[:, 10]) * D
            + (self.drdp[:, 4] + self.drdp[:, 13]) * I
            + (self.drdp[:, 7] + self.drdp[:, 16]) * A,

            (self.drdp[:, 2] + self.drdp[:, 11]) * D
            + (self.drdp[:, 5] + self.drdp[:, 14]) * I
            + (self.drdp[:, 8] + self.drdp[:, 17]) * A,
        ])

        arr[0] = 0

        return arr

    def _e_NEV_star(self, e_DIA):
        D, I, A = e_DIA.T
        arr = np.column_stack([
            self.drdp[:, 0] * D
            + self.drdp[:, 3] * I
            + self.drdp[:, 6] * A,

            self.drdp[:, 1] * D
            + self.drdp[:, 4] * I
            + self.drdp[:, 7] * A,

            self.drdp[:, 2] * D
            + self.drdp[:, 5] * I
            + self.drdp[:, 8] * A
        ])

        # NB: station 0 is NOT blanket-zeroed here (unlike ``_e_NEV``). ``drdp``
        # seeds the station-0 depth column with the wellbore tangent (see
        # ``_drdp``), so a random depth source's own measurement error carries
        # its full variance at the surface (ISCWSA DRFR cov_VV(0) = mag^2).
        # inc/azi columns are zero at station 0 -> every non-depth term (and any
        # systematic depth term, whose weight vanishes at md=0) stays 0 there,
        # exactly matching the ISCWSA diagnostics.

        return arr

    def _sigma_e_NEV_systematic(self, e_NEV, e_NEV_star):
        """Correlated running sum for a systematic source (ISCWSA Rev5.13 eq. 27).

        A systematic source is fully correlated station-to-station, so its
        position contribution at station K is the vector SUM over the run,
        squared: ``(Σ_{k<K} e_k + e*_K)``. Here ``e_NEV`` (``e_k``) is the
        two-leg-coupled weight -- the station's effect on BOTH adjacent
        minimum-curvature segments -- accumulated over the prior stations, and
        ``e_NEV_star`` (``e*_K``) is the own-station star weight (the leg into K
        only) added at the current station. This returns that inner sum;
        ``cov_NEVs`` squares it (:meth:`_cov_NEV`).

        WHY THE FIRST LEG LOOKS "HEAVY" -- a recurring false alarm, NOT a bug.
        The star term ``e*_K`` adds the current station's own contribution ON TOP
        of the running sum, and at a surface root the first station additionally
        carries the Rev5 slot-attitude allowance (the ``result[1,3:9]*=2``
        doubling in :meth:`_drdp`, ISCWSA §4.7.1.1 eq. 32-34). Together these make
        core's first-leg covariance ~``(1 + 0.5/k)^2`` of a bare minimum-curvature
        propagation -- 1.5x at station 1, decaying ~1/k (measured 22.9% at k=5,
        1.8% at k=55). A physical Monte-Carlo started from a PERFECTLY KNOWN tie
        reads 1.0x, so it disagrees with core on the first leg by exactly this
        factor. The gap IS the mandated slot allowance plus the star term; both
        sides are correct. Do NOT "fix" core, and do NOT re-weight an independent
        MC to close it (that would fake an allowance the physical propagation
        deliberately omits). This is DISTINCT from the non-surface tie-leak
        correction (:meth:`cov_nev_at`, the ``smd[0] != 0.0`` guard), which was a
        genuine bug. See tests/test_iscwsa_surface_tieon.py.

        REVISION APPLICABILITY. The star-vector summation (eq. 27) is the general
        model framework -- ALL revisions. The surface slot allowance (the
        doubling) is Rev5 AND LATER only; Rev4 and earlier assume the slot
        attitude is known perfectly and get no doubling. Also excluded: COMPASS
        IPM imports, which carry their own tie-on (``tie_type`` rows) and must
        not have the ISCWSA doubling stacked on top. Gated by
        :meth:`_resolve_first_station_allowance`: the header's
        ``first_station_allowance`` where set, else :meth:`_wants_surface_tieon`
        (keyed on model framework + ``revision_number``, not a name-string
        suffix) at a surface root. ISCWSA's Rev 4 example calculator applies no
        allowance; the covariances listed in the ISCWSA standard clearance well
        set (r4, 2017) were generated with it on Rev 4
        (``first_station_allowance=True``).
        """
        return e_NEV_star + np.vstack(
            (
                e_NEV[0],
                np.cumsum(e_NEV, axis=0)[:-1]
            )
        )

    @staticmethod
    def _partial_star_drk(inc_i, azi_i, inc_q, azi_q, delta_md):
        """Own-station (``*``) position-weighting ``drk`` for the PARTIAL
        minimum-curvature leg from survey station ``i`` to an interior point
        ``q`` (``q`` playing the role of the leg's second station). Same form as
        ``drk_dDepth``/``drk_dInc``/``drk_dAz`` rows>=1, evaluated with the
        interior angles and the partial ``delta_md = md_q - md_i``. Returns the
        three (3,) NEV weight vectors ``(d_depth, d_inc, d_az)``.
        """
        vec_i = np.array([
            np.sin(inc_i) * np.cos(azi_i),
            np.sin(inc_i) * np.sin(azi_i),
            np.cos(inc_i),
        ])
        vec_q = np.array([
            np.sin(inc_q) * np.cos(azi_q),
            np.sin(inc_q) * np.sin(azi_q),
            np.cos(inc_q),
        ])
        d_depth = 0.5 * (vec_i + vec_q)
        d_inc = 0.5 * delta_md * np.array([
            np.cos(inc_q) * np.cos(azi_q),
            np.cos(inc_q) * np.sin(azi_q),
            -np.sin(inc_q),
        ])
        d_az = 0.5 * delta_md * np.array([
            -np.sin(inc_q) * np.sin(azi_q),
            np.sin(inc_q) * np.cos(azi_q),
            0.0,
        ])
        return d_depth, d_inc, d_az

    @staticmethod
    def _partial_plus1_drk(inc_i, azi_i, d_depth, delta_md):
        """Coupling (``drkplus1``) weights of the NEAR station ``i`` for the
        partial leg ``i -> q`` -- station i's measurement error acting through
        the partial out-leg (``drkplus1_dDepth/dInc/dAz`` rows, near-station
        angles + partial ``delta_md``). ``d_depth`` is ``_partial_star_drk``'s
        depth weight (``drkplus1_dDepth == -drk_dDepth``)."""
        p_depth = -d_depth
        p_inc = 0.5 * delta_md * np.array([
            np.cos(inc_i) * np.cos(azi_i),
            np.cos(inc_i) * np.sin(azi_i),
            -np.sin(inc_i),
        ])
        p_az = 0.5 * delta_md * np.array([
            -np.sin(inc_i) * np.sin(azi_i),
            np.sin(inc_i) * np.cos(azi_i),
            0.0,
        ])
        return p_depth, p_inc, p_az

    # course-length recurrence terms handled by the partial-course-length
    # interior convention (Codling SPE-187249; ISCWSA-validated weight funcs in
    # ``welleng.errors.tool_errors``). One-oracle with the symbolic
    # Propagator (2026-07-24 ruling).
    _COURSE_LENGTH_TERMS = ("XCLA", "XCLH")

    def _interior_prep(self):
        """Classify each error source for interior evaluation + cache the data
        the classes need. Cached once per model. Returns
        ``(classes, xcl_mag, tortuosity, vertical_inc_limit)`` where ``classes``
        maps each source name to one of:

        - ``"standard"`` -- the own-station ``drk * e_DIA`` reconstruction
          reproduces the stored ``e_NEV_star`` at EVERY station: exact analytical
          option-c interior (the ~29 ISCWSA weighting-function terms).
        - ``"course_length"`` -- XCLA/XCLH, the cross-station course-length
          recurrence terms (Max(Δangle, tortuosity·course-length)). Interior uses
          the partial-course-length convention (:meth:`_xcl_partial_enev`): NOT
          MC-validated (course length has no independent MC ground truth at a
          fractional point); a STATED convention, station-exact at f=0,1,
          continuous between. ``xcl_mag`` holds each such
          term's magnitude, reconstructed from its stored ``e_NEV`` (model-general
          -- reads the sheet value, not the function default).
        - ``"own_only"`` -- XCLA/XCLH under ``xcl_representation == 'dia'``: an
          interval angle error acting on its own leg only. Interior is
          ``cov_NEV[i] + outer(e(q))`` with ``e(q) = f * drk(i->q) . e_DIA[i+1]``
          (true azimuth, as the term is built), plus ``f**2`` times the
          lateral-direct part of ``e_NEV[i+1]`` near vertical. Station-exact at
          f=0,1; a stated convention, not MC-validated.
        - ``"linear"`` -- any other ring-fenced term (e.g. ABXY-TI*S, XYM*E) the
          ``drk * e_DIA`` form cannot reproduce and that is not a course-length
          term: falls back to linear covariance interpolation. Self-protecting
          (surface-tie-on first-leg terms land here too), safe.
        """
        cached = getattr(self, "_interior_prep_cache", None)
        if cached is not None:
            return cached
        md, inc, azi = self.survey_rad.T
        azt = self.survey.azi_true_rad
        tort = float(getattr(self.errors, "tortuosity", 0.0) or 0.0)
        vlim = float(getattr(self.survey.header, "vertical_inc_limit", 0.0))
        dmd = md[1:] - md[:-1]
        classes, xcl_mag = {}, {}
        xcl_dia = getattr(
            self.survey.header, "xcl_representation", "nev_direct"
        ) == "dia"
        for name, src in self.errors.errors.items():
            if name in self._COURSE_LENGTH_TERMS and xcl_dia:
                classes[name] = "own_only"
                continue
            if name in self._COURSE_LENGTH_TERMS:
                classes[name] = "course_length"
                xcl_mag[name] = self._reconstruct_xcl_mag(
                    name, src, md, inc, azt, dmd, tort, vlim
                )
                continue
            ok = True
            for k in range(1, len(md)):
                ddk, dik, dak = self._partial_star_drk(
                    inc[k - 1], azi[k - 1], inc[k], azi[k], md[k] - md[k - 1]
                )
                D, I, A = src.e_DIA[k]
                recon = self._to_position_frame(ddk * D + dik * I + dak * A)
                ref = src.e_NEV_star[k]
                scale = max(1e-9, float(np.max(np.abs(ref))))
                if np.max(np.abs(recon - ref)) > 1e-6 * scale:
                    ok = False
                    break
            classes[name] = "standard" if ok else "linear"
        cached = (classes, xcl_mag, tort, vlim)
        self._interior_prep_cache = cached
        return cached

    def _interior_stacks(self):
        """Per-class source arrays, stacked once per model, for :meth:`cov_nev_at`.

        A single interior evaluation touches every error source -- 35 on the
        default MWD model -- and looping them in Python costs more than the
        arithmetic does: at 3-vector sizes numpy's per-call overhead dominates,
        and the loop issued ~37 separate ``np.outer`` products per query. These
        stacks let one query be evaluated with a handful of array ops over the
        SOURCE axis instead.

        This vectorises over SOURCES within a single scalar query. It does NOT
        make the public entry point batched -- ``cov_nev_at`` takes one measured
        depth and returns one (3, 3) -- and there is deliberately no per-leg or
        per-query cache here: everything below is model-invariant, built once and
        indexed.

        Returns a dict with, for the ``"standard"`` sources, ``e_DIA`` (S, n, 3),
        ``e_NEV_star`` (S, n, 3), ``sigma_e_NEV`` (S, n, 3) and the boolean
        ``random`` mask (S,), plus ``cov_random`` (n, 3, 3), the per-station sum
        of the random sources' ``cov_NEV - outer(e_NEV_star, e_NEV_star)``, which
        is the query-independent part of their contribution.
        """
        cached = getattr(self, "_interior_stacks_cache", None)
        if cached is not None:
            return cached
        classes, _, _, _ = self._interior_prep()
        std = [s for n, s in self.errors.errors.items()
               if classes[n] == "standard"]
        lin = [s for n, s in self.errors.errors.items()
               if classes[n] == "linear"]
        n = len(self.survey_rad)
        z3 = np.zeros((0, n, 3))
        e_dia = np.array([s.e_DIA for s in std]) if std else z3
        e_star = np.array([s.e_NEV_star for s in std]) if std else z3
        rand = np.array([s.propagation == 'random' for s in std], dtype=bool)
        # sigma_e_NEV is the correlated running sum, so it is only read on the
        # NON-random branch. A random source may carry a per-section (n, 3, 3)
        # form instead of (n, 3) (the carried-init terms -- DBHR / DECR / DRFR),
        # which will not stack; those rows are zero-filled and never indexed.
        sig = np.zeros((len(std), n, 3))
        for k, s in enumerate(std):
            if not rand[k]:
                sig[k] = s.sigma_e_NEV
        cov_random = np.zeros((n, 3, 3))
        for s, is_rand in zip(std, rand):
            if is_rand:
                cov_random += s.cov_NEV - np.einsum(
                    'ki,kj->kij', s.e_NEV_star, s.e_NEV_star
                )
        cov_linear = (np.sum([s.cov_NEV for s in lin], axis=0)
                      if lin else np.zeros((n, 3, 3)))
        # At a vertical station a weight with 1/sin(inc) has no value; the
        # station takes ISCWSA's vertical-hole substitute (Rev 5.13 Sec 11.5),
        # a position-space vector that replaces the Jacobian's. Such a station
        # is found where a source's stored vectors differ from the Jacobian's
        # (its tie station 0 included, zero under the substitute). A leg
        # touching one takes that source linearly between its station
        # covariances (cov_nev_at), which keeps the leg exact at both
        # stations: the partial-leg Jacobian would otherwise carry the
        # station's raw e_DIA, which the stored vectors never used.
        vlim = float(getattr(self.survey.header, "vertical_inc_limit", 0.0))
        vert = np.asarray(self.survey_rad[:, 1]) < vlim
        subst = np.zeros((len(std), n), dtype=bool)
        if vert.any():
            for k, src in enumerate(std):
                dia = np.nan_to_num(np.asarray(src.e_DIA, dtype=float),
                                    nan=0.0, posinf=0.0, neginf=0.0)
                own = (self._to_position_frame(self._e_NEV(dia)),
                       self._to_position_frame(self._e_NEV_star(dia)))
                kept = (src.e_NEV, src.e_NEV_star)
                same = np.ones(n, dtype=bool)
                for a, b in zip(own, kept):
                    same &= np.all(np.isclose(a, b, rtol=1e-9, atol=1e-12),
                                   axis=-1)
                subst[k] = vert & ~same
        cov_std = (np.array([s.cov_NEV for s in std]) if std
                   else np.zeros((0, n, 3, 3)))
        cached = dict(
            e_DIA=e_dia, e_NEV_star=e_star, sigma_e_NEV=sig, random=rand,
            cov_random=cov_random, cov_linear=cov_linear,
            subst=subst, cov_std=cov_std,
            # per-std-source propagation mode (aligned with sigma_e_NEV rows) --
            # lets a consumer select which persistence class carries forward
            # (e.g. 'global' geomag/declination persists across tool/BHA).
            propagation=np.array([s.propagation for s in std], dtype=object),
        )
        self._interior_stacks_cache = cached
        return cached

    @staticmethod
    def _reconstruct_xcl_mag(name, src, md, inc, azt, dmd, tort, vlim):
        """Recover an XCLA/XCLH term's magnitude from its stored ``e_NEV`` (the
        direction unit-norms to 1, so ``mag = ||e_NEV[k]|| / (Δmd_k * w_k)`` is
        constant across stations). Model-general -- reads the model's actual
        magnitude, not the ``tool_errors`` function default."""
        if name == "XCLA":
            azw = ((azt[1:] - azt[:-1] + np.pi) % (2 * np.pi)) - np.pi
            geom = np.abs(np.sin(inc[1:]) * np.sin(np.abs(azw)))
            geom[inc[:-1] < vlim] = 0.0
        else:  # XCLH
            geom = np.abs(inc[1:] - inc[:-1])
        w = np.maximum(geom, tort * dmd)
        denom = dmd * w
        good = denom > 0
        if not np.any(good):
            return 0.0
        return float(np.nanmedian(
            np.linalg.norm(src.e_NEV[1:], axis=1)[good] / denom[good]
        ))

    def _xcl_partial_enev(self, name, mag, tort, vlim, inc_i, azt_i,
                          inc_q, azt_q, Lq):
        """XCLA/XCLH e_NEV over the partial course length ``Lq`` = md_q - md_i,
        with min-curve interior angles ``inc_q, azt_q`` -- the partial-interval
        evaluation of the ISCWSA-validated weight (``tool_errors.XCLA``/``XCLH``).
        NEV-direct (``e_NEV_star == e_NEV``)."""
        if name == "XCLA":
            aw = ((azt_q - azt_i + np.pi) % (2 * np.pi)) - np.pi
            s_q = 0.0 if inc_i < vlim else abs(
                np.sin(inc_q) * np.sin(abs(aw))
            )
            w = max(s_q, tort * Lq)
            return mag * Lq * w * np.array([-np.sin(azt_q), np.cos(azt_q), 0.0])
        w = max(abs(inc_q - inc_i), tort * Lq)
        return mag * Lq * w * np.array([
            np.cos(inc_q) * np.cos(azt_q),
            np.cos(inc_q) * np.sin(azt_q),
            -np.sin(inc_q),
        ])

    def cov_nev_at(self, md):
        """Arc-faithful ISCWSA covariance at an interior measured depth ``md``.

        Evaluates the (3, 3) NEV covariance at the point at ``md`` on the
        minimum-curvature arc, by propagating each error source's stored station
        values through the partial-leg interpolation Jacobian -- NOT by interpolating
        the assembled covariance matrix linearly between stations (which
        under-reports the separation factor by up to ~25% near doglegs) and NOT
        by inserting ``md`` as a real survey station (which would add a spurious
        extra measurement and perturb the propagation). The interpolated point
        is not a new measurement: it inherits the bounding stations' sources.

        The partial-leg step is the balanced-tangential one
        (:meth:`_partial_star_drk`, the ``drk`` form on the partial leg), for either
        ``dp_basis``. The result reproduces the station covariance at both ends of a
        leg and is continuous in ``md``. Between stations the interior point's
        attitude error is the arc-fraction blend of the two stations' attitude
        errors (weights ``1-f`` and ``f``, below). The blend equals the derivative
        of the balanced-tangential partial step at the stations only; between
        them it differs from it at first order in the leg's dogleg (on a 30 m
        leg with a 3.4 degree dogleg, by up to about 5% in one attitude column
        at mid-leg). It is not the covariance of the realised minimum-curvature
        arc either, from which it differs at first order in the dogleg, most
        near vertical and near horizontal. Its rate of change along the
        wellbore jumps at each station, so a separation factor built on it is
        continuous but has a kink at a station. With ``dp_basis='min_curve'`` the
        stations take the minimum-curvature basis and the interior keeps the
        balanced-tangential partial step. References: Corcutt (2026), An Exact
        Continuous Interior Ellipse of Uncertainty for Minimum-Curvature
        Wellbore Surveys, version 1.1, Equations (2)-(5),
        doi:10.5281/zenodo.24726315 (the blend); Corcutt (2026),
        Minimum-Curvature Position Sensitivities for the Wellbore Survey Error
        Model, Sections 2.3 and 2.6, doi:10.5281/zenodo.24721741 (the basis).

        For an interior point ``q`` at arc-fraction ``f`` on leg ``[i, i+1]``,
        station ``i`` and station ``i+1`` both drive the partial leg, so the
        interior propagates BOTH: the own weight
        ``drk(i->q)`` (far station) AND station i's out-leg coupling
        ``drkplus1(i->q)`` (near station). This is exact at BOTH ends -- the
        own-only form (drk alone) is exact at f->1 but drops the coupling and
        biases f->0 by ~1 leg. With ``qi = drk(i->q).e_DIA[i]``,
        ``qj = drk(i->q).e_DIA[i+1]``, ``coup = drkplus1(i->q).e_DIA[i]``:

        - systematic/global/well (correlated vector sum):
          ``sigma(q) = (1-f) qi + f qj + sigma_e_NEV[i] + coup``,
          contributing ``outer(sigma(q))``.
        - random (two INDEPENDENT measurements -> two outer products):
          ``cov_NEV[i] - outer(e_NEV_star[i]) + outer(g_i) + outer(g_j)`` with
          ``g_i = e_NEV_star[i] + coup + (1-f) qi`` and ``g_j = f qj`` -- the
          partial q-own term splits (1-f)/f across the two stations (the arc
          tangent's Jacobian ~ f; exact at both ends, to that approximation in
          the interior).

        XCLA/XCLH (the course-length recurrence terms, typically dominant on
        deviated wells) use the partial-course-length convention
        (``cov_NEV[i] + outer(e_NEV(i->q))``, :meth:`_xcl_partial_enev`) -- a
        STATED convention (not MC-validated: course length has no independent MC
        ground truth at a fractional point), station-exact at f=0,1. With
        ``xcl_representation == 'dia'`` they are instead interval angle errors
        acting on their own leg only (:meth:`_interior_prep` class
        ``"own_only"``), also station-exact at f=0,1 and equal to the
        course-length form on a hold leg. Any
        remaining ring-fenced term (:meth:`_interior_prep` class ``"linear"``)
        uses linear covariance interpolation. Reproduces the
        stored ``cov_NEV[i+1]`` at ``f -> 1`` to machine precision.

        On the first leg from a surface station only that station's depth
        error couples into the leg, as in the station vectors. A source that
        takes the ISCWSA vertical-hole substitute at either station of a leg
        (Rev 5.13 Sec 11.5) is interpolated linearly between its station
        covariances on that leg, exact at both stations.

        INTERIOR ACCURACY IS GEOMETRY-DEPENDENT — do not read "exact at both
        ends" as "accurate throughout". Both this boundary-anchored form and
        the continuous-transport form are FIRST-ORDER interior
        approximations of a nonlinear propagation; the interpolated-position
        Monte Carlo is the oracle, and the two forms diverge from it most where
        the ``1/sin(inc)`` azimuth weights are ill-conditioned.

        Both columns below are from ONE run against the SAME MC realisation
        (welleng 0.26.0): 30 m survey 0-3000 m
        building vertical to 60 deg over 300-1800 m, interior point ``f = 0.5``,
        interpolated-position MC at N = 300,000 seed 7, ``dp_basis`` balanced
        tangent, smooth measurement terms only (XCLA/XCLH excluded — an
        NEV-direct ``e_DIA`` has no clean measurement-space MC):

            inc 18 deg (low-inc build)   core 19.03%   continuous 2.87%
            inc 36 deg                   core  2.73%   continuous 0.56%
            inc 60 deg                   core  0.38%   continuous 0.21%

        Read it as: the two forms STRADDLE the MC, the continuous one closer,
        and the gap is largest at low inclination (~6-7x at 18 deg, seed-stable)
        and CLOSES toward the MC noise floor (~0.4% at this N) by 40-60 deg.
        **Not a flat ratio** — the 36 and 60 deg rows are both at the noise
        floor, so the ratio there is noise-limited rather than a real 5x.

        So this form OVER-states relative to MC, materially below ~30 deg.
        Station values (``f = 0`` and ``f = 1``) are unaffected — those are
        exact. Aligning the boundary form to the continuous transport is tracked
        for 0.27; until then, treat sub-30 deg inclination interiors as
        indicative and take a station value, or a continuous-transport form,
        where the number is load-bearing.

        (An earlier version of this table shipped in 0.26.0rc9 with a stale
        continuous column — 9.1 / 1.6 / 0.16 — measured before a constant VV
        double-count was removed from it. It overstated that column's
        error, so the published "~2x closer" UNDER-sold the gap. Withdrawn in
        rc14, replaced here with the provenance above.)

        Parameters
        ----------
        md : float
            Measured depth of the interior point (survey depth units), within
            the survey: ``survey.md[0] <= md <= survey.md[-1]``.

        Returns
        -------
        numpy.ndarray
            The (3, 3) NEV covariance at ``md``.

        Raises
        ------
        ValueError
            If ``md`` lies outside the survey. There is no covariance above the
            first station or beyond the last one to report; extrapolating the
            partial-leg weights would return a plausible matrix for a depth that
            was never surveyed.
        """
        return self._interior_cov(md)

    def _interior_cov(self, md, per_source=False):
        """The body of :meth:`cov_nev_at`. With ``per_source`` it returns, in
        place of the summed covariance, ``(terms, tie)``: ``terms`` maps each
        source to ``("vec", v)``, its correlated NEV vector at ``md`` (a
        systematic standard source), or ``("cov", c)``, its (3, 3) covariance
        there (every other source); ``tie`` is the first station's
        uncorrelated term. Their sum is the covariance :meth:`cov_nev_at`
        returns, before symmetrisation."""
        smd, sinc, sazi = self.survey_rad.T
        if not smd[0] <= md <= smd[-1]:
            raise ValueError(
                f"md={md} is outside the survey ({smd[0]} to {smd[-1]}); "
                "cov_nev_at does not extrapolate.")
        n = len(smd)
        i = int(np.searchsorted(smd, md) - 1)
        i = max(0, min(i, n - 2))
        seg = smd[i + 1] - smd[i]
        f = 0.0 if seg == 0.0 else float((md - smd[i]) / seg)

        # interior attitude from the arc kernel (grid azimuth), turned to this
        # model's true azimuth by the header's grid convergence -- a rotation
        # about vertical, which the arc commutes with. Not the true-grid
        # difference at station i: at a vertical station the grid azimuth is
        # stored as 0 while the true one keeps its input value. Where the
        # interior is itself vertical its azimuth is undefined, and the
        # model's own station azimuth is used, as at the stations.
        inc_q, azi_q = self.survey._leg_inc_azi(i, md - smd[i])
        azi_q = (sazi[i] if inc_q == 0.0
                 else azi_q + self.survey.header.convergence)

        Lq = md - smd[i]
        # partial-leg weights [i -> q]: drk (own, far station = q) and drkplus1
        # (coupling, near station = i). Both are needed so the interior is exact
        # at BOTH ends (option-c's own-only term is exact at f->1 but drops
        # station i's partial out-leg coupling, biasing f->0 by ~1 leg).
        dd, di, da = self._partial_star_drk(
            sinc[i], sazi[i], inc_q, azi_q, Lq
        )
        pd, pi_, pa = self._partial_plus1_drk(sinc[i], sazi[i], dd, Lq)
        classes, xcl_mag, tort, vlim = self._interior_prep()
        # interior TRUE azimuth (XCLA/XCLH weights use azi_true); grid->true
        # convergence is carried at station i and applied to the interior grid azi.
        azt = self.survey.azi_true_rad
        azt_q = azi_q + (azt[i] - sazi[i])
        # STANDARD sources, all at once over the source axis (see
        # _interior_stacks): the physics below is identical to the per-source
        # form, only the loop is gone. J maps a source's (D, I, A) to NEV
        # through the partial-leg weights, so `E @ J` is `dd*D + di*I + da*A`
        # for every source in one product.
        st = self._interior_stacks()
        # rows are NEV vectors in true north; turned to the position frame of
        # the stored per-source vectors they are combined with
        J = self._to_position_frame(np.stack((dd, di, da)))      # drk(i->q)
        Jp = self._to_position_frame(np.stack((pd, pi_, pa)))    # drkplus1(i->q)
        E_i, E_j = st["e_DIA"][:, i], st["e_DIA"][:, i + 1]
        if i == 0 and not self._first_station_is_root:
            # A NON-surface tie station (md[0] != 0) is a fixed origin whose
            # measurement error does not propagate downstream (e_NEV[0] = 0, and
            # the interpolated-position Monte Carlo zeros it), yet the partial-leg
            # terms qi/coup are built from the RAW e_DIA[0], leaking its error into
            # the first leg's interior (~11% at the leg midpoint). Zero it so the
            # first leg is consistent with the tie everywhere else.
            #
            # A SURFACE tie (md[0] == 0) is NOT zeroed: there the model seeds
            # station 0's depth error into the propagation (star[0] =
            # tangent_0 * e_DIA_depth[0]), so its contribution is real and the
            # first leg is already station-exact without this adjustment. Zeroing
            # it there would REMOVE the seed and break exactness at station 1.
            E_i = np.zeros_like(E_i)
        # A station's azimuth error is carried to q as the lateral angle it
        # is, sin(inc) * dA, and turned back to an azimuth at q's inclination:
        # a weight with 1/sin(inc) (an x/y-axis term at a near-vertical
        # station) is otherwise applied at q, where sin(inc_q) no longer
        # cancels it. Exact at both ends; zero where q is vertical, as an
        # azimuth error there moves nothing.
        s_q = np.sin(inc_q)
        r_i = np.sin(sinc[i]) / s_q if s_q > 0.0 else 0.0
        r_j = np.sin(sinc[i + 1]) / s_q if s_q > 0.0 else 0.0
        qi = (E_i * np.array([1.0, 1.0, r_i])) @ J   # drk(i->q) . e_DIA[i]
        qj = (E_j * np.array([1.0, 1.0, r_j])) @ J   # drk(i->q) . e_DIA[i+1]
        # station-i partial coupling. At a surface root only its depth seed
        # couples: the station vectors never carry station 0's inclination or
        # azimuth error onward (e_NEV[0] is zero and e_NEV_star[0] has no angle
        # term). Coupled, a source with an inclination error at a vertical
        # surface station (Rev4 XYM3, ABXY-TI1S) doubled its sigma at station 1.
        E_c = E_i * np.array([1.0, 0.0, 0.0]) if i == 0 else E_i
        coup = E_c @ Jp
        rand = st["random"]
        # a source with a vertical-hole substitute at either end of this leg
        # leaves the vector sums and is taken linearly between its station
        # covariances (see _interior_stacks)
        sub = st["subst"][:, i] | st["subst"][:, i + 1]
        e_star_i, sig_i, cov_sub = st["e_NEV_star"][:, i], st["sigma_e_NEV"][:, i], 0.0
        if sub.any():
            keep = (~sub)[:, None]
            qi, qj, coup = qi * keep, qj * keep, coup * keep
            e_star_i, sig_i = e_star_i * keep, sig_i * keep
            cs = st["cov_std"][sub]
            cov_sub = (cs[:, i] + f * (cs[:, i + 1] - cs[:, i])).sum(axis=0)
            rs = sub & rand                 # their share of the pre-summed part
            si = st["e_NEV_star"][rs, i]
            cov_sub = cov_sub - (st["cov_std"][rs, i]
                                 - np.einsum('si,sj->sij', si, si)).sum(axis=0)
        # random: two INDEPENDENT measurements -> two outer products. The partial
        # q-own term splits (1-f)/f between stations i and i+1 (arc-tangent
        # Jacobian ~ f; exact at both ends, approximate in the interior). Both
        # endpoints recover cov_NEV[i]/[i+1] exactly. The query-independent
        # `cov_NEV - outer(e_NEV_star, e_NEV_star)` part is pre-summed.
        g_i = e_star_i[rand] + coup[rand] + (1.0 - f) * qi[rand]
        g_j = f * qj[rand]
        # systematic / global / well: correlated vector sum.
        sg = ((1.0 - f) * qi[~rand] + f * qj[~rand]
              + sig_i[~rand] + coup[~rand])
        terms = {} if per_source else None
        if per_source:
            names = [nm for nm in self.errors.errors
                     if classes[nm] == "standard"]
            r_row = np.cumsum(rand) - 1          # row of a source in g_i / g_j
            s_row = np.cumsum(~rand) - 1         # row of a source in sg
            for k, nm in enumerate(names):
                if sub[k]:
                    c = st["cov_std"][k]
                    terms[nm] = ("cov", c[i] + f * (c[i + 1] - c[i]))
                elif rand[k]:
                    a, b = g_i[r_row[k]], g_j[r_row[k]]
                    e = st["e_NEV_star"][k, i]
                    terms[nm] = ("cov", st["cov_std"][k, i] - np.outer(e, e)
                                 + np.outer(a, a) + np.outer(b, b))
                else:
                    terms[nm] = ("vec", sg[s_row[k]])
            cov = np.zeros((3, 3))
        else:
            cov = (
                st["cov_random"][i] + cov_sub
                + np.einsum('si,sj->ij', g_i, g_i)
                + np.einsum('si,sj->ij', g_j, g_j)
                + np.einsum('si,sj->ij', sg, sg)
            )
        for name, src in self.errors.errors.items():
            cls = classes[name]
            c = None
            if cls == "course_length":
                enq = self._to_position_frame(self._xcl_partial_enev(
                    name, xcl_mag[name], tort, vlim,
                    sinc[i], azt[i], inc_q, azt_q, Lq
                ))
                c = src.cov_NEV[i] + np.outer(enq, enq)
            elif cls == "own_only":
                tdd, tdi, tda = self._partial_star_drk(
                    sinc[i], azt[i], inc_q, azt_q, Lq
                )
                fdd, fdi, fda = self._partial_star_drk(
                    sinc[i], azt[i], sinc[i + 1], azt[i + 1], seg
                )
                D, I, A = src.e_DIA[i + 1]
                full = self._to_position_frame(fdd * D + fdi * I + fda * A)
                # e_NEV[i+1] minus its angle part is the lateral-direct floor
                # (XCLA near vertical); it scales with the course length squared.
                enq = (f * self._to_position_frame(tdd * D + tdi * I + tda * A)
                       + f * f * (src.e_NEV[i + 1] - full))
                c = src.cov_NEV[i] + np.outer(enq, enq)
            elif cls == "linear":
                c = src.cov_NEV[i] + f * (src.cov_NEV[i + 1] - src.cov_NEV[i])
            if c is not None:
                if per_source:
                    terms[name] = ("cov", c)
                else:
                    cov += c
        # the first station's own term carried uncorrelated: it acts over the
        # first half of the first leg and is whole beyond it
        tie = self.errors.cov_NEV_tie * (min(1.0, 2.0 * f) ** 2 if i == 0 else 1.0)
        if per_source:
            return terms, tie
        cov += tie
        # A covariance is symmetric; enforce it against floating-point drift from
        # the outer-product sums so downstream (e.g. the Mahalanobis solve) sees
        # a clean symmetric matrix.
        return 0.5 * (cov + cov.T)

    def _cov_NEV_carry_per_section(self, e_NEV, e_NEV_star, sections):
        """Per-continuous-section RSS of the systematic running-sum outer
        products (ISCWSA v5.13 Sec 7.3 pt14 / eqs 44-46).

        A RANDOM carried initialisation seed (a ``carry_only`` term, e.g. the
        gyro-compass init GRN-INIT) is propagated *systematic within* each
        continuous survey section but RE-RANDOMISES at every re-initialisation
        (a drop below the stationary init gate followed by a rebuild). Its
        covariance is therefore the root-sum-square (independent sum) of the
        per-section systematic running-sum outer products

            Sum_sec (Sum_{i in sec} e)(Sum_{i in sec} e)^T

        rather than one fully-correlated cumsum across the whole well
        (Sum_all e)(Sum_all e)^T. ``sections`` are the maximal continuous runs
        (``ToolError._continuous_sections``); a single section reduces this to
        the standard single outer product, so non-re-initialised wells are
        bit-identical. ``sigma_e_NEV`` (consumed by ``clearance.py``) is left
        as the global running sum -- only ``cov_NEV`` becomes the RSS.
        """
        cov_NEV = np.zeros((e_NEV.shape[0], 3, 3))
        for start, stop in sections:
            mask = np.zeros(e_NEV.shape[0], dtype=bool)
            mask[start:stop] = True
            e_sec = np.where(mask[:, None], e_NEV, 0.0)
            e_sec_star = np.where(mask[:, None], e_NEV_star, 0.0)
            sigma_sec = self._sigma_e_NEV_systematic(e_sec, e_sec_star)
            cov_NEV += cov_from_vec(sigma_sec)
        return cov_NEV

    def _generate_error(
        self,
        code,
        e_DIA,
        propagation='systematic',
        NEV=True,
        e_NEV=None,
        e_NEV_star=None,
        sections=None
    ):
        if not NEV:
            return e_DIA
        else:
            cov_DIA = cov_from_vec(e_DIA)
            if e_NEV is None:
                e_NEV = self._e_NEV(e_DIA)
                e_NEV_star = self._e_NEV_star(e_DIA)
            # every vector arrives in true-north NEV (from _e_NEV, or built by
            # the caller); this is the one place it is turned to the position
            # frame
            e_NEV = self._to_position_frame(e_NEV)
            e_NEV_star = self._to_position_frame(e_NEV_star)
            if propagation in ('systematic', 'global', 'well'):
                # ``sigma_e_NEV`` stays the global systematic running sum (it
                # is consumed by ``clearance.py``). When ``sections`` is given
                # -- only for a ``carry_only`` random init seed under the
                # per-section re-init regime -- ``cov_NEV`` becomes the eqs
                # 44-46 per-section RSS instead of the single fully-correlated
                # outer product. A single section reduces to the same result,
                # so non-re-initialised wells are bit-identical.
                sigma_e_NEV = self._sigma_e_NEV_systematic(e_NEV, e_NEV_star)
                if sections is None:
                    cov_NEV = cov_from_vec(sigma_e_NEV)
                else:
                    cov_NEV = self._cov_NEV_carry_per_section(
                        e_NEV, e_NEV_star, sections
                    )
            elif propagation == 'random':
                sigma_e_NEV = np.cumsum(cov_from_vec(e_NEV), axis=0)
                cov_NEV = np.add(
                    cov_from_vec(e_NEV_star),
                    np.concatenate(
                        (
                            np.zeros((1, 3, 3)),
                            sigma_e_NEV[:-1]
                        ), axis=0)
                    )
            else:
                raise ValueError(
                    f"Error term {code!r}: unknown propagation mode "
                    f"{propagation!r}.")

            return ErrorModel.Error(
                code,
                propagation,
                e_DIA,
                cov_DIA,
                e_NEV,
                e_NEV_star,
                sigma_e_NEV,
                cov_NEV
            )

    def cov_dia_at(self, md, exclude=None):
        """DIA-space (survey-parameter) covariance at ``md``, SI (m, rad, rad).

        The (3, 3) covariance of the (measured-depth, inclination, azimuth) error
        -- the pre-propagation intermediate of ``C_nev = V C_dia V^T`` and the
        natural space for combining two surveys of the same well. Unlike
        :meth:`cov_nev_at`, this is a **linear interpolation** of the per-station
        ``cov_DIA`` between the bounding stations: measurement-space uncertainty
        is smooth in measured depth, so the arc-faithful partial-leg propagation
        that NEV needs (to avoid the ~25% dogleg under-report) does not apply here.

        Parameters
        ----------
        md : float
            Measured depth, within the survey range.
        exclude : iterable of str, optional
            Error-source codes to omit from the sum. Use it to drop terms that
            are non-physical for angle fusion -- notably the local-curvature
            terms ``XCLA`` / ``XCLH``, which represent between-station curvature
            representation uncertainty (they inflate raw sigma_inc to several
            degrees), not the tool's angular measurement at the station. See
            ``projects/specs/2026-08-26_dia_space_survey_fusion.md``.

        Returns
        -------
        numpy.ndarray
            (3, 3) DIA covariance, SI (m, rad, rad).
        """
        te = self.errors                       # ToolError
        if exclude:
            exclude = set(exclude)
            terms = [np.asarray(v.cov_DIA) for k, v in te.errors.items()
                     if k not in exclude]
            cov = (np.sum(terms, axis=0) if terms
                   else np.zeros((len(self.survey_rad), 3, 3)))
        else:
            cov = te.cov_DIAs
        smd = self.survey_rad[:, 0]
        n = len(smd)
        i = int(np.searchsorted(smd, md) - 1)
        i = max(0, min(i, n - 2))
        seg = smd[i + 1] - smd[i]
        f = 0.0 if seg == 0.0 else float((md - smd[i]) / seg)
        return (1.0 - f) * cov[i] + f * cov[i + 1]

    def drk_dDepth(self, survey):
        """Derivative of position with respect to measured depth at each station.

        Equal to 0.5 * (unit_vec[i] + unit_vec[i+1]) in NEV coordinates --
        the direction-cosine part of minimum curvature without the RF or
        delta_md. When the survey starts at the zero datum (md[0] == 0) station
        0 has no segment above it and takes the full station-0 wellbore tangent
        instead of the half-segment average: a depth error at the first station
        shifts the along-hole position by the full tangent (ISCWSA random depth
        carries its full variance at the surface, DRFR cov_VV(0) = mag^2). A
        survey that starts below the datum (md[0] != 0) is tied on, so its
        station 0 stays zero (see ``_drdp``). This row-0 value is consumed only
        by ``_e_NEV_star`` (``drkplus1_dDepth`` slices ``[1:]``).

        Parameters
        ----------
        survey : array_like
            Survey stations as (md, inc_rad, azi_rad) rows.

        Returns
        -------
        numpy.ndarray
            Shape (n, 3) array of NEV derivatives.
        """
        _, inc1, azi1 = np.array(survey[:-1]).T
        _, inc2, azi2 = np.array(survey[1:]).T
        si1, si2 = np.sin(inc1), np.sin(inc2)
        ca1, ca2 = np.cos(azi1), np.cos(azi2)
        sa1, sa2 = np.sin(azi1), np.sin(azi2)
        NEV = 0.5 * np.stack((
            si1 * ca1 + si2 * ca2,       # N
            si1 * sa1 + si2 * sa2,       # E
            np.cos(inc1) + np.cos(inc2), # V
        ), axis=-1)
        md0, i0, a0 = np.array(survey[0]).T
        if self._first_station_is_root:
            row0 = np.array([
                np.sin(i0) * np.cos(a0),
                np.sin(i0) * np.sin(a0),
                np.cos(i0),
            ])
        else:
            row0 = np.zeros(3)
        return np.vstack((row0, NEV))

    def drk_dInc(self, survey):
        """Derivative of position with respect to inclination at each station.

        Parameters
        ----------
        survey : array_like
            Survey stations as (md, inc_rad, azi_rad) rows.

        Returns
        -------
        numpy.ndarray
            Shape (n, 3) array of NEV derivatives.

        Note
        ----
        The N/E columns are azimuth-dependent even at ``inc == 0`` (½·Δmd·cos(inc)
        ·{cos,sin}(azi)). ``Survey`` canonicalises azimuth to 0 at vertical
        stations (see ``Survey._make_angles``); a consumer feeding this model
        WITHOUT that preprocessing must apply ``azi = where(inc == 0, 0, azi)``
        first, or the covariance diverges at vertical stations.
        """
        md1, inc1, azi1 = np.array(survey[:-1]).T
        md2, inc2, azi2 = np.array(survey[1:]).T
        delta_md = md2 - md1

        N = np.array(0.5 * ((delta_md) * np.cos(inc2) * np.cos(azi2)))
        E = np.array(0.5 * ((delta_md) * np.cos(inc2) * np.sin(azi2)))
        V = np.array(0.5 * (-delta_md * np.sin(inc2)))

        # Rev5+ surface tie-on (Def. of ISCWSA Error Model §4.7.1.1, eq. 32):
        # double the FIRST station's full inc column (N,E,V), not just inc-N.
        # ISCWSA well #1 is vertical-North at station 1 so only N is non-zero
        # there, but E/V bite for a deviated slot. Only at a true surface root
        # (md[0] == 0); a below-datum tie-on carries station 0 externally. rev4
        # predates the tie-on.
        if self._first_station_allowance:
            N[0] *= 2
            E[0] *= 2
            V[0] *= 2

        return np.vstack(
            (
                np.array(np.zeros((1, 3))),
                np.stack((N, E, V), axis=-1)
            )
        )

    def drk_dAz(self, survey):
        """Derivative of position with respect to azimuth at each station.

        Parameters
        ----------
        survey : array_like
            Survey stations as (md, inc_rad, azi_rad) rows.

        Returns
        -------
        numpy.ndarray
            Shape (n, 3) array of NEV derivatives.
        """
        md1, inc1, azi1 = np.array(survey[:-1]).T
        md2, inc2, azi2 = np.array(survey[1:]).T
        delta_md = md2 - md1

        N = np.array(-0.5 * ((delta_md) * np.sin(inc2) * np.sin(azi2)))
        E = np.array(0.5 * ((delta_md) * np.sin(inc2) * np.cos(azi2)))
        V = np.zeros_like(N)

        # Rev5+ surface tie-on (Def. of ISCWSA Error Model §4.7.1.1, eq. 32):
        # double the FIRST station's azi column (N,E; azi-V is identically 0).
        # Only at a true surface root (md[0] == 0); a below-datum tie-on carries
        # station 0 externally.
        if self._first_station_allowance:
            N[0] *= 2
            E[0] *= 2

        return np.vstack(
            (
                np.array(np.zeros((1, 3))),
                np.stack((N, E, V), axis=-1)
            )
        )

    def drkplus1_dDepth(self, survey):
        """Derivative of next-station position with respect to measured depth.

        Parameters
        ----------
        survey : array_like
            Survey stations as (md, inc_rad, azi_rad) rows.

        Returns
        -------
        numpy.ndarray
            Shape (n, 3) array of NEV derivatives.
        """
        return np.vstack(
            (
                self.drk_dDepth(survey)[1:] * -1,
                np.array(np.zeros((1, 3)))
            )
        )

    def drkplus1_dInc(self, survey):
        """Derivative of next-station position with respect to inclination.

        Parameters
        ----------
        survey : array_like
            Survey stations as (md, inc_rad, azi_rad) rows.

        Returns
        -------
        numpy.ndarray
            Shape (n, 3) array of NEV derivatives.
        """

        md2, inc2, azi2 = np.array(survey[:-1]).T
        md3, inc3, azi3 = np.array(survey[1:]).T
        delta_md = md3 - md2

        N = np.array(0.5 * ((delta_md) * np.cos(inc2) * np.cos(azi2)))
        E = np.array(0.5 * ((delta_md) * np.cos(inc2) * np.sin(azi2)))
        V = np.array(0.5 * (-(delta_md) * np.sin(inc2)))

        return np.vstack(
            (
                np.stack((N, E, V), axis=-1),
                np.array(np.zeros((1, 3)))
            )
        )

    def drkplus1_dAz(self, survey):
        """Derivative of next-station position with respect to azimuth.

        Parameters
        ----------
        survey : array_like
            Survey stations as (md, inc_rad, azi_rad) rows.

        Returns
        -------
        numpy.ndarray
            Shape (n, 3) array of NEV derivatives.
        """
        md2, inc2, azi2 = np.array(survey[:-1]).T
        md3, inc3, azi3 = np.array(survey[1:]).T
        delta_md = md3 - md2

        N = np.array(-0.5 * ((delta_md) * np.sin(inc2) * np.sin(azi2)))
        E = np.array(0.5 * ((delta_md) * np.sin(inc2) * np.cos(azi2)))
        V = np.zeros_like(N)

        return np.vstack(
            (
                np.stack((N, E, V), axis=-1),
                np.array(np.zeros((1, 3)))
            )
        )

    @staticmethod
    def _tangents(inc, azi):
        """Unit wellbore tangents in NEV for angle arrays (radians)."""
        return np.stack((
            np.sin(inc) * np.cos(azi),
            np.sin(inc) * np.sin(azi),
            np.cos(inc),
        ), axis=-1)

    @classmethod
    def _mc_leg_disp(cls, md1, inc1, azi1, md2, inc2, azi2):
        """Exact minimum-curvature NEV displacement of the leg (md1,inc1,azi1) ->
        (md2,inc2,azi2).

        The minimum-curvature displacement is the balanced-tangential chord
        ``0.5 * dmd * (t1 + t2)`` scaled by the ratio factor
        ``RF = (2/DL) * tan(DL/2)``, where ``DL`` is the dogleg (subtended angle
        between the two unit tangents). ``RF -> 1`` as ``DL -> 0`` (the straight
        leg), so a straight interval reduces to the balanced-tangential chord.
        This reproduces the survey's reconstructed min-curvature positions to
        machine precision -- it is the trajectory the well is defined on.

        Arrays are accepted (one row per leg) so the Jacobian below can be
        differenced in a vectorised sweep.
        """
        t1 = cls._tangents(inc1, azi1)
        t2 = cls._tangents(inc2, azi2)
        dmd = np.asarray(md2, float) - np.asarray(md1, float)
        cos_dl = np.clip(np.sum(t1 * t2, axis=-1), -1.0, 1.0)
        dl = np.arccos(cos_dl)
        # RF = (2/DL) tan(DL/2); removable singularity at DL=0 (RF -> 1).
        safe = dl > 1e-7
        rf = np.where(safe, (2.0 / np.where(safe, dl, 1.0)) * np.tan(dl / 2.0), 1.0)
        return 0.5 * dmd[..., None] * rf[..., None] * (t1 + t2)

    @staticmethod
    def _rf_and_k(dl):
        """The minimum-curvature ratio factor ``RF = (2/DL) tan(DL/2)`` and the
        scalar ``K = RF'(DL) / sin(DL)`` that appears in its angle-derivative,
        evaluated stably through the removable singularity at ``DL = 0``.

        ``RF -> 1`` and ``K -> 1/6`` as ``DL -> 0``. Below a small threshold both
        are taken from their leading Taylor series (``RF = 1 + DL^2/12``,
        ``K = 1/6 + 11 DL^2/180``) to avoid the ``0/0`` in ``RF`` and the
        catastrophic cancellation in ``RF'(DL) = (sec^2(DL/2) - RF)/DL``; above it
        the closed forms are well-conditioned. No branch on the Jacobian itself --
        only this scalar pair is series-guarded.
        """
        small = dl < 1e-3
        dl_safe = np.where(small, 1.0, dl)
        rf_exact = (2.0 / dl_safe) * np.tan(dl_safe / 2.0)
        rf = np.where(small, 1.0 + dl * dl / 12.0, rf_exact)
        rf_prime = (1.0 / dl_safe) * (1.0 / np.cos(dl_safe / 2.0) ** 2 - rf_exact)
        k = np.where(
            small, 1.0 / 6.0 + 11.0 * dl * dl / 180.0,
            rf_prime / np.sin(dl_safe),
        )
        return rf, k

    def _drdp_min_curve(self, survey):
        """Minimum-curvature dp basis: the analytic Jacobian of the exact
        min-curvature position wrt the survey measurements (``dp_basis='min_curve'``).

        The default balanced-tangential ``_drdp`` weights a leg by the tangent
        average alone; the minimum-curvature basis weights it by the actual arc --
        the ratio factor ``RF`` AND its angle-derivatives (the leg direction
        shifts, not just its magnitude). It is the dp basis CONSISTENT with the
        min-curvature trajectory the survey is reconstructed on, differs from
        balanced-tangential by O(interval^2) (~0.1% of the total covariance at
        30 m, growing with dogleg -- within the ISCWSA inter-implementation band),
        and is validated against a symbolic min-curve Jacobian and
        its Monte-Carlo. Opt-in: the default ``'balanced_tangent'`` reproduces the
        published ISCWSA numbers exactly.

        A leg's displacement is ``D = 0.5 * dmd * RF * (t1 + t2)``
        (:meth:`_mc_leg_disp`).
        Differentiating wrt an angle ``th`` of a bounding station, with
        ``u = t1.t2 = cos(DL)`` so ``dDL/dth = -(du/dth)/sin(DL)``:

            dD/dth = 0.5 * dmd * ( -K * (du/dth) * (t1 + t2) + RF * dt/dth )

        where ``K = RF'(DL)/sin(DL)`` (:meth:`_rf_and_k`). At a straight leg
        ``du/dth -> 0`` (the derivative of a unit dot product at coincidence), so
        the arc terms vanish and the basis reduces to balanced-tangential SMOOTHLY
        -- no DL->0 special case is needed. Depth derivatives carry no RF term
        (``RF`` is angle-only): ``dD/dmd2 = 0.5 * RF * (t1 + t2)``.

        The surface-boundary conventions (station-0 direct depth seed and the Rev5
        surface tie-on doubling) are dp-basis-independent and applied identically
        to :meth:`_drdp`.
        """
        survey = np.asarray(survey, float)
        n = len(survey)
        md, inc, azi = survey.T
        si, ci = np.sin(inc), np.cos(inc)
        sa, ca = np.sin(azi), np.cos(azi)
        t = self._tangents(inc, azi)                              # (n,3) tangents
        dt_di = np.stack((ci * ca, ci * sa, -si), axis=-1)        # dt/dinc
        dt_da = np.stack((-si * sa, si * ca, np.zeros_like(si)), axis=-1)  # dt/dazi

        t1, t2 = t[:-1], t[1:]
        dmd = np.diff(md)
        u = np.clip(np.sum(t1 * t2, axis=-1), -1.0, 1.0)
        dl = np.arccos(u)
        rf, kk = self._rf_and_k(dl)
        tsum = t1 + t2
        half = 0.5 * dmd[:, None]
        rf_c, kk_c = rf[:, None], kk[:, None]

        result = np.zeros((n, 18))

        # own leg [k-1 -> k], wrt station k (the '2' side); rows 1..n-1
        du_di2 = np.sum(t1 * dt_di[1:], axis=-1)[:, None]
        du_da2 = np.sum(t1 * dt_da[1:], axis=-1)[:, None]
        result[1:, 0:3] = 0.5 * rf_c * tsum                       # drk_dDepth
        result[1:, 3:6] = half * (-kk_c * du_di2 * tsum + rf_c * dt_di[1:])
        result[1:, 6:9] = half * (-kk_c * du_da2 * tsum + rf_c * dt_da[1:])

        # next leg [k -> k+1], wrt station k (the '1' side); rows 0..n-2
        du_di1 = np.sum(dt_di[:-1] * t2, axis=-1)[:, None]
        du_da1 = np.sum(dt_da[:-1] * t2, axis=-1)[:, None]
        result[:-1, 9:12] = -0.5 * rf_c * tsum                    # drkplus1_dDepth
        result[:-1, 12:15] = half * (-kk_c * du_di1 * tsum + rf_c * dt_di[:-1])
        result[:-1, 15:18] = half * (-kk_c * du_da1 * tsum + rf_c * dt_da[:-1])

        # surface-boundary conventions (identical to _drdp)
        if self._first_station_is_root:
            result[0, 0:3] = [si[0] * ca[0], si[0] * sa[0], ci[0]]
        if self._first_station_allowance:
            result[1, 3:9] *= 2
        return result

    def _drdp(self, survey):
        '''
        Jacobian of position wrt survey parameters, computed in a single trig
        pass.  Returns array of shape (n, 18): columns 0-2 drk_dDepth,
        3-5 drk_dInc, 6-8 drk_dAz, 9-11 drkplus1_dDepth,
        12-14 drkplus1_dInc, 15-17 drkplus1_dAz.

        The ``dp_basis`` header selects the leg weighting: the default
        ``'balanced_tangent'`` (this method, the ISCWSA standard, exact-published)
        or ``'min_curve'`` (:meth:`_drdp_min_curve`, the trajectory-consistent
        basis).

        Station-data convention: each station k's measurement error propagates
        through BOTH adjacent minimum-curvature segments -- [k-1->k] (the
        ``drk_*`` columns) and [k->k+1] (the ``drkplus1_*`` columns), summed
        in ``_e_NEV`` as ``(drdp[:,0]+drdp[:,9])*D + ...``. This is the N+/-1
        ("station above and below") variant, NOT the N-2/N-1 ("two previous")
        variant. It is the variant that reproduces the ISCWSA MWD reference to
        ~5e-5 (tests/test_iscwsa_mwd_error.py); SPE 90408 gyro Appendix E may
        use the other interpretation, contributing to its ~0.6% inter-
        implementation residual. See the welleng validation notes ("Known
        differences") and ISCWSA "Test Profile Differences" (CDR-SM-03).
        '''
        if getattr(self.survey.header, 'dp_basis', 'balanced_tangent') \
                == 'min_curve':
            return self._drdp_min_curve(survey)
        survey = np.array(survey)
        n = len(survey)
        md, inc, azi = survey.T
        si, ci = np.sin(inc), np.cos(inc)
        sa, ca = np.sin(azi), np.cos(azi)
        half_dmd = 0.5 * np.diff(md)          # shape (n-1,)

        result = np.zeros((n, 18))

        # drk_dDepth: rows 1..n-1
        dc_N = 0.5 * (si[:-1] * ca[:-1] + si[1:] * ca[1:])
        dc_E = 0.5 * (si[:-1] * sa[:-1] + si[1:] * sa[1:])
        dc_V = 0.5 * (ci[:-1] + ci[1:])
        result[1:, 0] = dc_N
        result[1:, 1] = dc_E
        result[1:, 2] = dc_V

        # Station-0 direct depth-measurement derivative -- ONLY for a survey
        # that starts at the zero datum (md[0] == 0, a true surface root). A
        # depth error at that first station shifts the along-hole position by
        # the FULL wellbore tangent (not the half-segment min-curvature average
        # -- there is no segment above station 0), so the ISCWSA random-depth
        # source carries its full variance at the surface: DRFR cov_VV(0) =
        # mag^2. Only the depth column is seeded -- inc/azi errors have zero
        # lever arm at station 0.
        #
        # When md[0] != 0 the survey starts BELOW the datum: station 0 is a
        # tie-on whose uncertainty is carried externally (a composed section's
        # freeze-carry tie, or a hierarchy sidetrack inheriting its parent), so
        # NO fresh direct-depth term is added -- the row-0 depth column stays 0,
        # exactly as the pre-0.25.0 datum. This keeps the station-0 term local
        # to the random branch AND preserves the composition/hierarchy tie
        # invariant that a sub-run's station 0 injects no new error.
        if self._first_station_is_root:
            result[0, 0] = si[0] * ca[0]
            result[0, 1] = si[0] * sa[0]
            result[0, 2] = ci[0]

        # drk_dInc: rows 1..n-1 (wrt inc at station i+1)
        result[1:, 3] = half_dmd * ci[1:] * ca[1:]
        result[1:, 4] = half_dmd * ci[1:] * sa[1:]
        result[1:, 5] = -half_dmd * si[1:]

        # drk_dAz: rows 1..n-1 (wrt azi at station i+1)
        result[1:, 6] = -half_dmd * si[1:] * sa[1:]
        result[1:, 7] = half_dmd * si[1:] * ca[1:]

        # Rev5+ surface tie-on (Definition of ISCWSA Error Model §4.7.1.1,
        # eq. 32): from Revision 5 the slot attitude is allowed its own
        # measurement error, of the same magnitude as a downhole survey. This is
        # modelled by doubling the FIRST station's inc AND azi weighting columns
        # -- the full middle and right-hand columns of eq. (10), i.e. inc-{N,E,V}
        # and azi-{N,E} (azi-V is identically 0). Applied after both columns are
        # populated, and ONLY when :meth:`_wants_surface_tieon` is true -- an
        # ISCWSA-standard Rev5+ model (Rev4/earlier predate it; COMPASS IPM
        # imports carry their own tie-on and are excluded).
        #
        # NB the ISCWSA reference well #1 is vertical-North at station 1
        # (inc=azi=0), so only the inc-N term is non-zero there; doubling inc-N
        # alone reproduces the reference, but the E/V/azi terms matter for a
        # deviated first survey (see tests/test_iscwsa_surface_tieon.py).
        #
        # Only at a true surface root (md[0] == 0). A sub-survey starting below
        # the datum (md[0] != 0 -- a composed/hierarchy tie-on) carries its
        # station-0 attitude uncertainty externally, so no fresh slot allowance
        # is injected. Mirrors the station-0 depth (DRFR) gate above and the
        # composition/hierarchy tie invariant.
        #
        # Consequence (documented once in :meth:`_sigma_e_NEV_systematic`): this
        # doubling makes the first leg ~1.5x a bare minimum-curvature MC. That is
        # the mandated slot allowance, NOT a bug -- do not re-weight an MC to it.
        if self._first_station_allowance:
            result[1, 3:9] *= 2

        # drkplus1_dDepth: rows 0..n-2 (negated dc)
        result[:-1, 9]  = -dc_N
        result[:-1, 10] = -dc_E
        result[:-1, 11] = -dc_V

        # drkplus1_dInc: rows 0..n-2 (wrt inc at station i)
        result[:-1, 12] = half_dmd * ci[:-1] * ca[:-1]
        result[:-1, 13] = half_dmd * ci[:-1] * sa[:-1]
        result[:-1, 14] = -half_dmd * si[:-1]

        # drkplus1_dAz: rows 0..n-2 (wrt azi at station i)
        result[:-1, 15] = -half_dmd * si[:-1] * sa[:-1]
        result[:-1, 16] = half_dmd * si[:-1] * ca[:-1]

        return result

    def _drdp_sing(self, survey):
        '''
        survey1 is previous survey station (with inc and azi in radians)
        survey2 is current survey station
        survey3 is next survey station (with inc and azi in radians)
        '''
        md1, inc1, azi1 = np.array(survey[:-2]).T
        md2, inc2, azi2 = np.array(survey[1:-1]).T
        md3, inc3, azi3 = np.array(survey[2:]).T
        double_delta_md = md3 - md1
        delta_md = md2 - md1

        return dict(
            double_delta_md=double_delta_md,
            delta_md=delta_md,
            azi2=azi2
        )


def get_errors(error):
    """Extract the six unique covariance components from a 3x3 NEV matrix.

    Parameters
    ----------
    error : numpy.ndarray
        A 3x3 covariance matrix in NEV coordinates.

    Returns
    -------
    list
        [nn, ee, vv, ne, nv, ev] covariance components.
    """
    nn, ne, nv = error[0]
    _, ee, ev = error[1]
    _, __, vv = error[2]

    return [nn, ee, vv, ne, nv, ev]


def make_diagnostic_data(survey):
    """Build a per-station diagnostic breakdown of all error model components.

    Parameters
    ----------
    survey : welleng.survey.Survey
        A welleng Survey with an attached ErrorModel (survey.err).

    Returns
    -------
    dict
        Nested dict keyed by MD, then error code, containing the six
        unique covariance components and a TOTAL row summing all codes.
    """
    diagnostic = {}
    dia = np.stack((survey.md, survey.inc_deg, survey.azi_grid_deg), axis=1)
    for i, d in enumerate(survey.md):
        diagnostic[d] = {}
        total = []
        for k, v in survey.err.errors.errors.items():
            diagnostic[d][k] = get_errors(v.cov_NEV[i])
            total.extend(diagnostic[d][k])
        diagnostic[d]['TOTAL'] = np.sum((np.array(
            total
        ).reshape(-1, len(diagnostic[d][k]))), axis=0)
    return diagnostic
