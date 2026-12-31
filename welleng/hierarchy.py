"""Well hierarchy + wellbore network graph — the container surveys hang on.

This models the master-data hierarchy that a survey (and its error/clearance
results) attaches to, and the **wellbore network graph** used to propagate
*relative* position uncertainty correctly between wellbores that share ancestry.

OSDU schema source (the canonical Well-Known-Schemas this maps to):
``https://community.opengroup.org/osdu/data/data-definitions`` — WKS JSON under
``Generated/master-data/`` (e.g. ``Wellbore.1.x.0.json``, ``Well``, ``Field``,
``Organisation``) and entity-relationship docs under ``E-R/master-data/``.

Hierarchy (maps to OSDU master-data — see that doc for the field-level mapping,
grounded separately):

    Organisation -> Field -> Site(WellSiteStructure) -> Well(slot + Datum)
        -> Wellbore* -> Survey

The **wellbore graph** is a *forest*: every wellbore section has a parent — a
parent wellbore (a sidetrack/lateral kicked off at ``kickoff_md``) or, for a
*root* wellbore, the **Well** (its surface location). Wells on one **Site**
share the site's geodetic CRS + convergence (common systematic -> cancels in
relative use); each Well carries its own slot position (+ ``slot_radial_error``)
and local datum (RKB). EDM cross-check confirms the spine
``CD_PROJECT(CRS) -> CD_SITE -> CD_WELL(slot,datum)
-> CD_WELLBORE(parent_wellbore_id) -> survey``.

Why a graph (the load-bearing reason). For relative error between two
wellbores (e.g. two laterals off one parent, or two sidetracks) you must NOT
sum their full independent uncertainties — the survey they share up to the
divergence point carries the SAME systematic errors, which cancel in the
relative sense. Walking to the **lowest common ancestor (LCA)** splits the two
paths into a shared trunk (systematic-common) and two divergent branches
(independent); only the divergent parts sum. This is the correct multilateral /
sidetrack relative-uncertainty treatment and the basis for anti-collision
between wells of common ancestry.

"""
from __future__ import annotations

import math
from dataclasses import dataclass, field
from typing import Iterator, Optional


# --------------------------------------------------------------------------- #
# master-data hierarchy (OSDU-aligned; exact kind/field names wired separately)
# --------------------------------------------------------------------------- #
@dataclass(frozen=True)
class DatumRealisation:
    """One survey-in of a datum's position — a link in the datum's document
    chain.

    A platform / wellhead location is not a fact, it is a *measurement*, and
    it gets re-measured: an installed platform is often re-surveyed years
    later with better technology, moving the reference every well on it hangs
    off. The industry habit of silently overwriting the wellhead coordinates
    destroys the audit trail and mixes wells computed under different origin
    realisations. A ``DatumRealisation`` is one such measurement, kept
    forever: what was measured, when, by which source document, how far it
    moved the datum, and how well it is now known.

    Parameters
    ----------
    id : str
        Unique realisation identifier (e.g. ``"D1-v2"``).
    date : str or None, default None
        Survey date, ``YYYY-MM-DD``.
    document : str or None, default None
        Reference to the source document (survey report number / URI) — the
        provenance link of the chain.
    shift : tuple of float, default (0, 0, 0)
        Position shift ``(dN, dE, dV)`` in metres FROM the superseded
        realisation to this one (the original realisation carries zeros).
    radial_error : float or None, default None
        1-sigma horizontal position uncertainty of THIS realisation, metres.
        A re-survey usually *reduces* this — the new realisation's value
        replaces (not adds to) the old one for absolute-positioning use.

        ``None`` means **NOT ESTABLISHED**, and ``0.0`` means *established as
        negligible*. They are different claims and only one of them is usually
        true: a datum whose uncertainty nobody recorded is not a perfectly
        known datum. Nothing in core consumes this yet, which is exactly why
        it is worth fixing now — the value becomes load-bearing the moment a
        relative-covariance path starts adding slot uncertainty, and by then
        every stored realisation would read as exact.
    supersedes : str or None, default None
        The ``id`` of the realisation this one supersedes; ``None`` for the
        original. Enforced append-only by :meth:`Datum.add_realisation`.
    """
    id: str
    date: Optional[str] = None
    document: Optional[str] = None
    shift: tuple[float, float, float] = (0.0, 0.0, 0.0)
    radial_error: Optional[float] = None
    supersedes: Optional[str] = None


@dataclass
class Datum:
    """A local spatial / depth datum (e.g. a platform RKB / wellhead reference).

    Represents the vertical reference a well's measured depths are quoted
    against (rotary kelly bushing, rotary table, wellhead, or mean sea level).
    A datum is attached per-Well but is typically physically shared by every
    wellbore drilled from one platform.

    Parameters
    ----------
    name : str
        Human-readable datum name / identifier.
    elevation : float, optional
        Datum elevation, in metres, above mean sea level (or the field
        reference given by ``reference``). ``None`` -- the default -- means
        NOT RECORDED, and is not the same as zero. Zero is a claim that the
        datum sits at the reference: offshore that says the rotary table is at
        sea level, understating every TVDSS by the air gap plus the RT height
        (commonly 20-45 m). An unrecorded elevation therefore stays ``None``
        so a consumer has to handle it, rather than reading a fabricated
        sea-level datum as a measured one.
    reference : str, optional
        The elevation reference frame — ``"MSL"``, ``"RKB"``, ``"RT"``,
        ``"seabed"``, and so on. Free-form by design (field data uses whatever
        the operator wrote), but :meth:`osdu_reference` maps it onto the OSDU
        ``VerticalMeasurementType`` vocabulary so the frame is expressible as a
        code rather than a habit. ``None`` -- the default -- means the frame
        was not recorded. It is NOT defaulted to ``"MSL"``: that would make an
        unrecorded frame indistinguishable from a stated one, and would let
        :meth:`osdu_reference` emit a confident ``MeanSeaLevel`` code derived
        from nothing.
    realisations : list of DatumRealisation, optional
        The datum's position-survey history, oldest first — an APPEND-ONLY
        document chain (see :class:`DatumRealisation`). Manage it through
        :meth:`add_realisation`; never overwrite an entry.

    Notes
    -----
    Because the datum is shared by every wellbore on a platform, the datum's
    own position error is a *common* systematic term between those wellbores
    and therefore cancels in relative (wellbore-to-wellbore) uncertainty use.
    **This is what makes a datum re-survey benign for on-platform work**: all
    wells on the platform move together under a datum shift, so their
    relative positions and relative covariance are invariant. Only absolute
    positioning — and relative work against wells NOT on this datum — changes.

    A wellbore records which realisation its positions were computed under via
    ``Wellbore.datum_realisation``; :meth:`shift_between` composes the chain's
    shifts so positions quoted under an old realisation can be re-referenced,
    and mixed-realisation comparisons become detectable instead of silent.
    """
    name: str
    elevation: Optional[float] = None      # above MSL; None == NOT RECORDED
    reference: Optional[str] = None        # see osdu_reference(); None == unrecorded
    realisations: list[DatumRealisation] = field(default_factory=list)

    # -- the reference frame, as a code ------------------------------------- #
    def osdu_reference(self) -> Optional[str]:
        """``reference`` as an OSDU ``VerticalMeasurementType`` code, or None.

        A depth datum is the one field that moves EVERY depth in the well if it
        is wrong, and it was carried here as a free string whose vocabulary
        lived in a trailing comment. This maps it onto the published list
        (``RotaryTable``, ``KellyBushing``, ``MeanSeaLevel``, ``DrillFloor``,
        ``Seafloor``, …).

        ``None`` means the string did not resolve confidently -- which is the
        honest answer for a bare ``"wellhead"``, since OSDU distinguishes the
        casing-head, tubing-head and top/bottom flanges and the input does not.
        It is also the answer when no frame was recorded at all.
        The stored ``reference`` is never rewritten.
        """
        if self.reference is None:
            return None
        from .osdu_ref import resolve       # lazy: keeps import light
        return resolve("VerticalMeasurementType", self.reference)

    # -- the document chain ------------------------------------------------- #
    def add_realisation(self, realisation: DatumRealisation) -> DatumRealisation:
        """Append a new position realisation to the chain (append-only).

        The first realisation may carry ``supersedes=None``; every subsequent
        one must supersede the current head, so the chain stays a single
        unbroken document trail.

        Raises
        ------
        ValueError
            If ``realisation.supersedes`` does not reference the current head,
            or its ``id`` already exists in the chain.
        """
        if any(r.id == realisation.id for r in self.realisations):
            raise ValueError(
                f"datum realisation id {realisation.id!r} already in the chain"
            )
        head = self.realisations[-1].id if self.realisations else None
        if realisation.supersedes != head:
            raise ValueError(
                f"realisation {realisation.id!r} must supersede the current "
                f"head {head!r}, got supersedes={realisation.supersedes!r} "
                "(the chain is append-only; do not rewrite history)"
            )
        self.realisations.append(realisation)
        return realisation

    @property
    def current_realisation(self) -> Optional[DatumRealisation]:
        """The head (most recent) realisation, or ``None`` if no chain."""
        return self.realisations[-1] if self.realisations else None

    def realisation(self, id_: str) -> DatumRealisation:
        """Return the realisation with ``id_``.

        Raises
        ------
        KeyError
            If the id is not in the chain.
        """
        for r in self.realisations:
            if r.id == id_:
                return r
        raise KeyError(f"no datum realisation {id_!r}")

    def shift_between(
        self, from_id: str, to_id: str
    ) -> tuple[float, float, float]:
        """Composed position shift ``(dN, dE, dV)`` from one realisation's
        frame to another's, in metres.

        Walks the chain: consecutive shifts add; walking backwards negates.
        Add the result to a position quoted under ``from_id`` to express it
        under ``to_id``.
        """
        ids = [r.id for r in self.realisations]
        i, j = ids.index(from_id), ids.index(to_id)
        lo, hi = sorted((i, j))
        # sum of shifts of realisations (lo, hi] — each realisation's shift is
        # FROM its predecessor, so the walk lo -> hi accumulates them.
        dn = de = dv = 0.0
        for r in self.realisations[lo + 1:hi + 1]:
            dn += r.shift[0]
            de += r.shift[1]
            dv += r.shift[2]
        if i > j:                       # walking backwards down the chain
            dn, de, dv = -dn, -de, -dv
        return (dn, de, dv)

    def provenance(self) -> list[tuple[str, Optional[str], Optional[str]]]:
        """The document chain as ``[(id, date, document), ...]``, oldest
        first — the audit trail of every position survey of this datum."""
        return [(r.id, r.date, r.document) for r in self.realisations]


@dataclass
class _Node:
    """Base for the master-data entities: an id, a human name, a parent ref.

    Parameters
    ----------
    id : str
        Unique node identifier (used as the graph key and for parent wiring).
    name : str, default ""
        Human-readable entity name.
    parent : _Node or None, default None
        The containing / kick-off parent entity, or ``None`` for a top node.
    """
    id: str
    name: str = ""
    parent: Optional["_Node"] = None


@dataclass
class Organisation(_Node):
    """Operating organisation — the top of the master-data hierarchy.

    Maps to OSDU ``master-data--Organisation``. Inherits the :class:`_Node`
    fields (``id``, ``name``, ``parent``); an Organisation normally has no
    parent.
    """


@dataclass
class Field(_Node):
    """A field / asset grouping the sites of a development.

    Maps to OSDU ``master-data--Field``. Inherits the :class:`_Node` fields;
    ``parent`` points to the owning :class:`Organisation`.
    """


@dataclass
class Site(_Node):
    """A site / surface structure grouping wells — a platform, pad, or subsea
    template.

    Maps to OSDU ``master-data--WellSiteStructure`` (EDM ``CD_SITE``). Carries
    the shared spatial reference for the wells drilled from it, so that the
    common geodetic terms can be identified and cancelled in relative use.

    Parameters
    ----------
    id : str
        Unique node identifier (inherited from :class:`_Node`).
    name : str, default ""
        Human-readable site name (inherited from :class:`_Node`).
    parent : _Node or None, default None
        The owning :class:`Field` (inherited from :class:`_Node`).
    crs : str or None, default None
        Geodetic coordinate reference system (zone / datum, e.g. ``"UTM-31N"``
        / ``"ED50"``) shared by every well on the site (EDM ``CD_PROJECT``).
    convergence : float or None, default None
        Grid-vs-true-north convergence, in radians, for the site origin.
    is_field_centre : bool, default False
        ``True`` if this site is the field-centre coordinate origin.
    location : tuple of float or None, default None
        Site map location as ``(northing, easting)``, in metres.

    Notes
    -----
    Wells on one site share ``crs`` and ``convergence`` — these are *common*
    systematic terms that cancel in the relative (wellbore-to-wellbore)
    uncertainty sense. Only the per-well slot offsets differ (see
    :class:`Well`).
    """
    crs: Optional[str] = None          # geodetic CRS (zone/datum), shared ref
    convergence: Optional[float] = None      # grid vs true north (rad)
    is_field_centre: bool = False
    location: Optional[tuple[float, float]] = None   # (northing, easting) map location


@dataclass
class Well(_Node):
    """A well — the surface location / wellhead the root wellbore(s) hang off.

    Maps to OSDU ``master-data--Well`` (EDM ``CD_WELL``). Holds the slot
    position and its uncertainty (the surface-location error source in relative
    uncertainty) together with the well's local depth datum.

    Parameters
    ----------
    id : str
        Unique node identifier (inherited from :class:`_Node`).
    name : str, default ""
        Human-readable well name (inherited from :class:`_Node`).
    parent : _Node or None, default None
        The owning :class:`Site` (inherited from :class:`_Node`).
    slot : tuple of float or None, default None
        Slot offset ``(ns, ew)`` from the site origin, in metres.
    slot_radial_error : float or None, default None
        Radial (1-sigma) slot-position uncertainty, in metres.
    wellhead_depth : float or None, default None
        Wellhead depth, in metres.
    datum : Datum or None, default None
        The per-well RKB / rotary depth datum (EDM ``CD_DATUM`` is per-well,
        not per-site).

    Notes
    -----
    Two wells on one site share the site CRS, so in relative uncertainty only
    their slot offsets and ``slot_radial_error`` differ — the shared CRS /
    convergence cancels (see :class:`Site`).
    """
    slot: Optional[tuple[float, float]] = None   # (ns, ew) offset from site origin
    #: 1-sigma slot-position uncertainty, metres. ``None`` = NOT ESTABLISHED;
    #: ``0.0`` = established as negligible. See DatumRealisation.radial_error.
    slot_radial_error: Optional[float] = None
    wellhead_depth: Optional[float] = None
    datum: Optional[Datum] = None                # per-well RKB/rotary datum


@dataclass
class Wellbore(_Node):
    """A wellbore *section* — a drilled hole.

    Maps to OSDU ``master-data--Wellbore`` (EDM ``CD_WELLBORE``). A wellbore is
    the unit the graph is built from: it is either a *root* wellbore (top hole,
    parented by a :class:`Well`) or a sidetrack / lateral kicked off another
    :class:`Wellbore`.

    Parameters
    ----------
    id : str
        Unique node identifier (inherited from :class:`_Node`).
    name : str, default ""
        Human-readable wellbore name (inherited from :class:`_Node`).
    parent : _Node or None, default None
        Either the :class:`Well` (root wellbore) or the :class:`Wellbore` this
        section kicked off from (sidetrack / lateral). The OSDU edge is
        ``Wellbore.KickOffWellbore`` / the EDM ``parent_wellbore_id``.
    kickoff_md : float or None, default None
        The tie / divergence measured depth on the parent, in metres — the
        point at which this section departs its parent. See Notes.
    survey : object, default None
        The section's survey (a ``welleng.survey.Survey`` / future MinCurve
        result; OSDU ``work-product-component--WellboreTrajectory``), covering
        ``[tie_on_md, td_md]``.
    survey_date : str or None, default None
        Survey acquisition date. An error-source correlation key: geomagnetic
        terms (declination / dip / B) are date + location dependent via secular
        variation.
    tool_id : str or None, default None
        Survey tool run identifier. An error-source correlation key: sections
        from the same tool run share that tool's systematic error.
    geomag_model : str or None, default None
        Geomagnetic model / IFR / IIFR reference used. An error-source
        correlation key.

    Notes
    -----
    ``kickoff_md`` is **derived**, not a native OSDU field — OSDU has no
    ``KickOffMD``. Infer it from the child trajectory's top MD relative to the
    parent (EDM supplies it directly via ``CD_SURVEY_HEADER.tie_on_depth``). It
    is the divergence point the relative-error split needs.

    The ``survey_date`` / ``tool_id`` / ``geomag_model`` fields are the
    error-source *context keys*. They decide how much two sections' errors
    correlate even when their trajectories are independent (divergent
    branches): sections sharing a key share that systematic error *source*, so
    it partly correlates between them — orthogonal to the graph ancestry. The
    datum and grid convergence come from the parent Well / Site and are shared
    keys too.
    """
    parent: Optional["_Node"] = None       # Well (root) or Wellbore (sidetrack)
    kickoff_md: Optional[float] = None      # DERIVED tie/divergence MD on the parent
    survey: object = None                   # welleng Survey / MinCurve result
    # --- error-source context (the correlation keys) ---------------------- #
    # These decide how much two sections' errors correlate even when their
    # *trajectories* are independent (divergent branches). Sections that share a
    # key share that systematic error SOURCE -> it partly correlates between
    # them (reduces relative independence), orthogonal to the graph ancestry.
    survey_date: Optional[str] = None   # acquisition date -> geomag terms are
                                        #   date+location dependent (secular var.)
    tool_id: Optional[str] = None           # same tool RUN -> shared tool systematic
    geomag_model: Optional[str] = None      # geomag model/IFR/IIFR reference used
    # (datum + grid convergence come from the parent Well/Site; also shared keys)
    datum_realisation: Optional[str] = None  # which DatumRealisation (id) this
    #   wellbore's positions were computed under -- pins the origin frame so a
    #   later datum re-survey never silently mixes frames (see Datum)


# --------------------------------------------------------------------------- #
# the wellbore network graph
# --------------------------------------------------------------------------- #
class WellNetwork:
    """A forest of wellbore sections rooted at wells / platforms.

    A lightweight forest (single parent per node) whose nodes are the
    master-data entities (Wellbores and their Well / Site / Field /
    Organisation ancestors) and whose parent -> child links encode "child
    kicks off / hangs off parent". Provides the ancestry queries (roots,
    leaves, lowest common
    ancestor) and the shared / divergent split that relative-error propagation
    needs, plus native JSON persistence.

    Notes
    -----
    The graph is a *forest*: every wellbore has a parent — a parent wellbore
    (sidetrack / lateral) or, for a root wellbore, its Well. The load-bearing
    reason for a graph is relative uncertainty: two wellbores of common
    ancestry share the same survey up to their divergence point, so those
    systematic errors are common and cancel in the relative sense. Walking to
    the lowest common ancestor splits the two paths into a shared trunk
    (systematic-common) and two independent divergent branches; only the
    divergent parts sum. See :meth:`relative_covariance`.

    Examples
    --------
    Build a small Site -> Well -> Wellbore tree with two laterals off one top
    hole, then query its topology.

    >>> from welleng.hierarchy import Site, Well, Wellbore, WellNetwork
    >>> net = WellNetwork()
    >>> site = Site(id='S1', name='PadA')
    >>> well = Well(id='W1', name='W1', parent=site)
    >>> top = Wellbore(id='WB1', name='TopHole', parent=well)
    >>> lat1 = Wellbore(id='WB2', name='Lat1', parent=top, kickoff_md=1000.0)
    >>> lat2 = Wellbore(id='WB3', name='Lat2', parent=top, kickoff_md=1200.0)
    >>> for n in (site, well, top, lat1, lat2):
    ...     _ = net.add(n)
    >>> [w.id for w in net.roots()]
    ['WB1']
    >>> sorted(w.id for w in net.leaves())
    ['WB2', 'WB3']
    >>> net.lowest_common_ancestor('WB2', 'WB3')
    'WB1'
    >>> net.shared_and_divergent('WB2', 'WB3')
    (['WB1', 'W1'], ['WB2'], ['WB3'])
    """

    def __init__(self) -> None:
        # forest storage: single parent per node, ordered children per parent
        self._children: dict[str, list[str]] = {}
        self._parents: dict[str, str] = {}
        self._nodes: dict[str, _Node] = {}

    # -- construction ------------------------------------------------------- #
    def add(self, node: _Node) -> _Node:
        """Add a node and wire its parent edge into the graph.

        Registers ``node`` in the network and, when its ``parent`` is a
        :class:`Well` (root wellbore) or a :class:`Wellbore` (sidetrack), adds
        the directed ``parent -> node`` edge. The full container ancestor chain
        (Well -> Site -> Field -> Organisation) is also registered so the whole
        hierarchy serialises and is queryable.

        Parameters
        ----------
        node : _Node
            The entity to add — typically a :class:`Wellbore` or :class:`Well`
            (container ancestors are pulled in automatically via ``parent``).

        Returns
        -------
        _Node
            The same ``node`` that was passed in (for chaining).

        Examples
        --------
        >>> from welleng.hierarchy import Well, Wellbore, WellNetwork
        >>> net = WellNetwork()
        >>> well = Well(id='W1', name='W1')
        >>> _ = net.add(Wellbore(id='WB1', name='TopHole', parent=well))
        >>> [w.id for w in net.roots()]
        ['WB1']
        """
        self._nodes[node.id] = node
        self._children.setdefault(node.id, [])
        parent = node.parent
        if isinstance(parent, (Well, Wellbore)):
            self._nodes.setdefault(parent.id, parent)
            self._children.setdefault(parent.id, [])
            if node.id not in self._children[parent.id]:
                self._children[parent.id].append(node.id)
            self._parents[node.id] = parent.id
        # register the full container ancestor chain (Well -> Site -> Field ->
        # Organisation) in _nodes so the whole hierarchy serialises + is queryable.
        p = parent
        while p is not None:
            self._nodes.setdefault(p.id, p)
            p = getattr(p, "parent", None)
        return node

    def node(self, id_: str) -> _Node:
        """Return the registered entity for a node id.

        Parameters
        ----------
        id_ : str
            The node identifier.

        Returns
        -------
        _Node
            The stored entity.

        Raises
        ------
        KeyError
            If no node with ``id_`` has been added.
        """
        return self._nodes[id_]

    # -- topology ----------------------------------------------------------- #
    def roots(self) -> list[Wellbore]:
        """Return the root wellbores of the forest.

        A root wellbore is one whose parent is a :class:`Well` rather than
        another wellbore — i.e. the top hole of a drilled tree, with no parent
        wellbore.

        Returns
        -------
        list of Wellbore
            The root wellbores, in insertion order.

        Examples
        --------
        >>> from welleng.hierarchy import Well, Wellbore, WellNetwork
        >>> net = WellNetwork()
        >>> well = Well(id='W1', name='W1')
        >>> _ = net.add(Wellbore(id='WB1', name='TopHole', parent=well))
        >>> [w.id for w in net.roots()]
        ['WB1']
        """
        return [
            n for n in self._wellbores()
            if isinstance(self._nodes.get(self._parent_id(n.id)), Well)
        ]

    def leaves(self) -> list[Wellbore]:
        """Return the leaf wellbores of the forest.

        A leaf wellbore has no children — a TD section or the deepest lateral
        on its branch.

        Returns
        -------
        list of Wellbore
            The childless wellbores.

        Examples
        --------
        >>> from welleng.hierarchy import Well, Wellbore, WellNetwork
        >>> net = WellNetwork()
        >>> well = Well(id='W1', name='W1')
        >>> top = Wellbore(id='WB1', name='TopHole', parent=well)
        >>> lat = Wellbore(id='WB2', name='Lat1', parent=top, kickoff_md=1000.0)
        >>> for n in (well, top, lat):
        ...     _ = net.add(n)
        >>> [w.id for w in net.leaves()]
        ['WB2']
        """
        return [
            n for n in self._wellbores()
            if not self._children.get(n.id)
        ]

    def ancestors(self, id_: str) -> list[str]:
        """Return the ancestry chain of a node, nearest-first.

        Walks parent edges from ``id_`` up to (and including) its root, so the
        returned list starts with ``id_`` itself and ends at the top container
        entity on that path.

        Parameters
        ----------
        id_ : str
            The node identifier to start from.

        Returns
        -------
        list of str
            Node ids from ``id_`` up to and including the root, nearest-first.
        """
        chain, cur = [], id_
        seen: set[str] = set()
        while cur is not None and cur not in seen:
            seen.add(cur)
            chain.append(cur)
            cur = self._parent_id(cur)
        return chain

    def lowest_common_ancestor(self, a: str, b: str) -> Optional[str]:
        """Return the lowest common ancestor (LCA) of two nodes.

        The LCA is the deepest node that is an ancestor of both ``a`` and ``b``
        — their divergence point in the forest.

        Parameters
        ----------
        a : str
            First node identifier.
        b : str
            Second node identifier.

        Returns
        -------
        str or None
            The id of the deepest shared ancestor, or ``None`` if the two nodes
            share no ancestry (e.g. different platforms).

        Examples
        --------
        >>> from welleng.hierarchy import Well, Wellbore, WellNetwork
        >>> net = WellNetwork()
        >>> well = Well(id='W1', name='W1')
        >>> top = Wellbore(id='WB1', name='TopHole', parent=well)
        >>> lat1 = Wellbore(id='WB2', name='Lat1', parent=top, kickoff_md=1000.0)
        >>> lat2 = Wellbore(id='WB3', name='Lat2', parent=top, kickoff_md=1200.0)
        >>> for n in (well, top, lat1, lat2):
        ...     _ = net.add(n)
        >>> net.lowest_common_ancestor('WB2', 'WB3')
        'WB1'
        """
        anc_a = self.ancestors(a)
        anc_b = set(self.ancestors(b))
        for node in anc_a:               # nearest-first from a
            if node in anc_b:
                return node
        return None

    def shared_and_divergent(
        self, a: str, b: str
    ) -> tuple[list[str], list[str], list[str]]:
        """Split the two ancestry paths at their lowest common ancestor.

        Partitions the ancestry of ``a`` and ``b`` into the shared trunk (the
        LCA and everything above it) and the two divergent branches below the
        LCA — the partition relative-error propagation is built on.

        Parameters
        ----------
        a : str
            First node identifier.
        b : str
            Second node identifier.

        Returns
        -------
        tuple of (list of str, list of str, list of str)
            ``(shared, branch_a, branch_b)`` where ``shared`` is the common
            trunk (LCA and above), ``branch_a`` is the divergent portion of
            ``a``'s ancestry below the LCA (nearest-first), and ``branch_b`` the
            same for ``b``. If the two nodes share no ancestry, ``shared`` is
            empty and each branch is the node's full ancestry.

        Notes
        -----
        Systematic errors on the shared trunk are COMMON to both wellbores and
        cancel in the relative sense; only the independent divergent branches
        sum. See :meth:`relative_covariance`.

        Examples
        --------
        >>> from welleng.hierarchy import Well, Wellbore, WellNetwork
        >>> net = WellNetwork()
        >>> well = Well(id='W1', name='W1')
        >>> top = Wellbore(id='WB1', name='TopHole', parent=well)
        >>> lat1 = Wellbore(id='WB2', name='Lat1', parent=top, kickoff_md=1000.0)
        >>> lat2 = Wellbore(id='WB3', name='Lat2', parent=top, kickoff_md=1200.0)
        >>> for n in (well, top, lat1, lat2):
        ...     _ = net.add(n)
        >>> net.shared_and_divergent('WB2', 'WB3')
        (['WB1', 'W1'], ['WB2'], ['WB3'])
        """
        lca = self.lowest_common_ancestor(a, b)
        anc_a = self.ancestors(a)
        anc_b = self.ancestors(b)
        if lca is None:
            return [], anc_a, anc_b          # no shared trunk -> fully independent
        branch_a = anc_a[: anc_a.index(lca)]
        branch_b = anc_b[: anc_b.index(lca)]
        shared = anc_a[anc_a.index(lca):]
        return shared, branch_a, branch_b

    # -- relative uncertainty (integration point with the error engine) ----- #
    def relative_covariance(
        self, a: str, b: str,
        md_a: Optional[float] = None, md_b: Optional[float] = None,
        error_model: str = "ISCWSA MWD Rev5.11",
        share_mode: Optional[str] = None,
    ):
        """Relative position covariance between two wellbores of common
        ancestry.

        Computes the NEV covariance of the *difference* in position between the
        compared points of wellbores ``a`` and ``b`` (their ends, or their
        point of closest approach — the anti-collision use), correctly
        cancelling the systematic errors carried by the survey they share up to
        their divergence point.

        Parameters
        ----------
        a : str
            First wellbore node identifier.
        b : str
            Second wellbore node identifier.
        md_a, md_b : float, optional
            Measured depth in metres of the compared point on each wellbore;
            the nearest station is used, TD when ``None``.
        error_model : str
            Error model used for a survey that carries none.
        share_mode : {None, 'all_independent', 'globals_shared', \
'globals_and_systematic_shared'}, optional
            Which error sources the divergent branches share below the
            side-track point (see Notes); ``None`` treats them as independent.

        Returns
        -------
        numpy.ndarray
            The 3x3 relative-position covariance matrix in the NEV frame, in
            metres squared.

        Raises
        ------
        ValueError
            If either wellbore has no survey attached (raised by the underlying
            :meth:`_abs_cov` helper).

        Notes
        -----
        The result is NOT the naive independent sum ``Cov(a) + Cov(b)``. There
        are two correlation dimensions:

        1. **Trajectory ancestry (the graph).** The *shared trunk* is the same
           physical survey inherited by both wellbores, so ALL of its error
           terms (systematic and the once-realised random) are common and
           CANCEL in the difference — net shared-trunk contribution is ~0. Only
           the *divergent branches* have independent trajectories.
        2. **Error-source context (the keys).** Even the divergent branches are
           not fully independent: where they share a source (``tool_id`` = same
           tool run, ``survey_date`` + location = same geomagnetic
           declination / dip / B, ``geomag_model`` / IFR, the Well ``datum`` /
           Site convergence) the *systematic* part of that term correlates
           between them, so::

               Cov_rel ~ Cov(branch_a) + Cov(branch_b)
                         - 2 * Cov_shared_source(branch_a, branch_b)

           with the shared trunk dropped. Drop the cross term (treat as
           independent) only when the branches share no tool / geomag / datum
           context. This is the multilateral / sidetrack relative-uncertainty
           rule.

        This implements the ISCWSA Side-track Clearance RP (2022) §3.2.2
        method (b) — "subtract the covariance at the Side-track point" — which
        is Williamson (2000, SPE-67616-PA) Eq. A-24 specialised to a
        fully-correlated shared trunk: with ``C_A = C_st + C_branchA`` and
        ``C_B = C_st + C_branchB``::

            C_rel = C_A(a) + C_B(b) - 2 * C_st   ( = C_branchA + C_branchB )

        where ``C_st`` is the absolute covariance at the deepest common
        (side-track) point. Each wellbore's absolute covariance comes from
        welleng's ``ErrorModel`` (``survey.cov_nev``); the surveys are assumed
        full-from-surface (as EDM definitive surveys are), so they agree over
        the shared trunk.

        The trunk cancellation is always applied. The source-context cross term
        between the divergent branches is applied when ``share_mode`` names
        shared sources: each shared source contributes
        ``(v_a − v_b)(v_a − v_b)ᵀ``, with ``v`` its signed position-error
        vector below the side-track point in each branch
        (:func:`welleng.conditioning.combine_covariances`). That is smaller than
        the independent sum where the branches weight the source alike and
        larger where they weight it oppositely, so neither ``share_mode`` is
        conservative in general. ``None`` or ``'all_independent'`` treats the
        divergent branches as independent.
        """
        import numpy as np
        # Mixed datum-realisation guard: if both wellbores pin an origin
        # realisation and they differ, their absolute positions are quoted in
        # DIFFERENT frames (a datum re-survey happened between them). The
        # relative covariance itself is frame-invariant, but any absolute
        # positions being differenced alongside it are not -- warn so the
        # caller re-references one side (Datum.shift_between) first.
        wb_a, wb_b = self.node(a), self.node(b)
        ra = getattr(wb_a, "datum_realisation", None)
        rb = getattr(wb_b, "datum_realisation", None)
        if ra is not None and rb is not None and ra != rb:
            import warnings
            warnings.warn(
                f"wellbores {a!r} and {b!r} pin different datum realisations "
                f"({ra!r} vs {rb!r}): their absolute positions are in "
                "different origin frames. Re-reference one side with "
                "Datum.shift_between before differencing positions.",
                stacklevel=2,
            )
        C_a = self._abs_cov(wb_a, md_a, error_model)
        C_b = self._abs_cov(wb_b, md_b, error_model)
        lca = self.lowest_common_ancestor(a, b)
        if lca is None:                          # no shared ancestry -> independent
            return C_a + C_b
        st_md = self._sidetrack_md(a, b)
        if st_md is None:
            # No kick-off MD on the divergent branch(es) -> can't locate the
            # shared trunk; fall back to the naive independent sum (no
            # cancellation), which is conservative (over-states relative).
            import warnings
            warnings.warn(
                f"relative_covariance({a!r}, {b!r}): the divergence "
                "(kick-off) MD is unavailable, so the shared trunk cannot be "
                "located and the naive independent sum is returned -- no "
                "cancellation, which OVER-states the relative uncertainty. "
                "Set Wellbore.kickoff_md on the divergent wellbore(s) to get "
                "the cancelling form.", stacklevel=2,
            )
            return C_a + C_b
        # Covariance at the side-track (divergence) point on the shared trunk.
        # Both wellbores share the trunk (full-from-surface surveys), so evaluate
        # it on a's survey.
        C_st = self._abs_cov(self.node(a), st_md, error_model)
        if share_mode is None or share_mode == "all_independent":
            # Shared trunk cancels; divergent branches treated as independent.
            return C_a + C_b - 2.0 * C_st
        # Per-term source-context sharing between the DIVERGENT branches (same
        # tool run / geomag era): each shared source acts on both branches
        # through its signed vector below the side-track point, combined by
        # welleng.conditioning under the requested share_mode (RP
        # same-job/different-job table).
        from .conditioning import combine_covariances
        st_wb = self.node(a)
        vec = {}
        for kind in ("global", "systematic"):
            ca, va = self._abs_vecs(wb_a, md_a, error_model, kind)
            cb, vb = self._abs_vecs(wb_b, md_b, error_model, kind)
            cs, vs = self._abs_vecs(st_wb, st_md, error_model, kind)
            codes = [c for c in ca if c in cb and c in cs]

            def pick(cc, v, codes=codes):
                """The vectors ``v`` (codes ``cc``) of the shared codes, in order."""
                return np.array([v[cc.index(c)] for c in codes]).reshape(-1, 3)
            st = pick(cs, vs)
            vec[kind] = ((pick(ca, va) - st)[None], (pick(cb, vb) - st)[None])
        br_a, br_b = C_a - C_st, C_b - C_st          # divergent-branch totals
        res = combine_covariances(
            br_a[None], br_b[None],
            vec_global_a=vec["global"][0], vec_global_b=vec["global"][1],
            vec_systematic_a=vec["systematic"][0],
            vec_systematic_b=vec["systematic"][1],
            share_mode=share_mode,
        )
        return np.asarray(res.cov_combined)[0]

    # -- covariance helpers ------------------------------------------------- #
    def _abs_cov(self, wb: "Wellbore", md, error_model: str):
        """Absolute (from-surface) NEV covariance of a wellbore at a depth.

        Returns the wellbore's own absolute position covariance at the nearest
        survey station to ``md`` (or at TD when ``md`` is ``None``), using the
        survey's cached ``cov_nev`` if present, otherwise computing it via
        welleng's ``ErrorModel``.

        Parameters
        ----------
        wb : Wellbore
            The wellbore whose survey covariance is required.
        md : float or None
            Measured depth, in metres, at which to sample the covariance; the
            nearest survey station is used. ``None`` selects the last (TD)
            station.
        error_model : str
            The welleng error-model name to apply when the survey has no cached
            covariance (e.g. ``"ISCWSA MWD Rev5.11"``).

        Returns
        -------
        numpy.ndarray
            The 3x3 absolute NEV covariance at the selected station, in metres
            squared.

        Raises
        ------
        ValueError
            If ``wb`` has no survey attached.
        """
        import numpy as np
        from .error import ErrorModel
        s = wb.survey
        if s is None:
            raise ValueError(f"wellbore {wb.id!r} has no survey")
        cov = getattr(s, "cov_nev", None)
        if cov is None:
            cov = ErrorModel(s, error_model=error_model).errors.cov_nev
        cov = np.asarray(cov)
        if md is None:
            return cov[-1]
        idx = int(np.argmin(np.abs(np.asarray(s.md) - md)))   # nearest station
        return cov[idx]

    def _abs_vecs(self, wb: "Wellbore", md, error_model: str, propagation: str):
        """Signed position-error vectors of one propagation's sources at ``md``.

        Returns the error sources of that propagation, as keys that do not
        depend on capitals (:func:`~welleng.errors.propagation.source_keys`),
        and their (k, 3)
        NEV vectors at one standard deviation, in metres, at the nearest station
        to ``md`` (TD when ``None``); a source's covariance is ``v vᵀ``. The
        survey's own error model is used where it has one, else ``error_model``.
        """
        import numpy as np
        from .error import ErrorModel
        from .errors.propagation import source_keys
        s = wb.survey
        if s is None:
            raise ValueError(f"wellbore {wb.id!r} has no survey")
        err = getattr(s, "err", None)
        if err is None:
            err = ErrorModel(s, error_model=error_model)
        idx = -1 if md is None else int(np.argmin(np.abs(np.asarray(s.md) - md)))
        key = source_keys(err.errors.errors)
        items = [(key[k], np.asarray(e.sigma_e_NEV, dtype=float)[idx])
                 for k, e in err.errors.errors.items() if e.propagation == propagation]
        return [k for k, _ in items], np.array([v for _, v in items]).reshape(-1, 3)

    def _sidetrack_md(self, a: str, b: str):
        """Return the deepest common measured depth of two wellbores.

        The side-track point is the shallower of the two branch kickoffs
        immediately below the wellbores' lowest common ancestor — the depth up
        to which both share a survey.

        Parameters
        ----------
        a : str
            First wellbore node identifier.
        b : str
            Second wellbore node identifier.

        Returns
        -------
        float or None
            The side-track measured depth, in metres, or ``None`` if one
            wellbore is an ancestor of the other (no distinct branch on one
            side) or a branch kickoff MD is missing.
        """
        _shared, branch_a, branch_b = self.shared_and_divergent(a, b)
        # The divergence is the shallower of the two branches' kick-offs. When one
        # wellbore is an ancestor of the other, only the descendant has a branch
        # below the LCA — its kick-off IS the divergence point (the ancestor's own
        # path below there is the other divergent branch).
        kos = []
        if branch_a and self.node(branch_a[-1]).kickoff_md is not None:
            kos.append(self.node(branch_a[-1]).kickoff_md)
        if branch_b and self.node(branch_b[-1]).kickoff_md is not None:
            kos.append(self.node(branch_b[-1]).kickoff_md)
        return min(kos) if kos else None

    # -- serialisation (native JSON save/load) ------------------------------ #
    def to_dict(self) -> dict:
        """Serialise the whole model to a JSON-safe dict.

        Emits the entity graph (each node's type + parent id) together with each
        wellbore's survey (raw md / inc / azi in radians + header + context
        keys). Round-trips via :meth:`from_dict`.

        Returns
        -------
        dict
            A plain, JSON-serialisable dict with keys
            ``"welleng_hierarchy_version"`` and ``"nodes"``.

        Notes
        -----
        Azimuth is serialised in the header's OWN north reference (grid / true /
        magnetic) and that reference is recorded alongside it, so the round-trip
        is frame-exact and never silently reinterprets one reference as another
        (grid and true differ by convergence; true and magnetic by declination,
        which is date + location dependent).

        This is the light welleng-native persistence form; :mod:`welleng.osdu`
        is the OSDU interchange form.
        """
        import numpy as np

        from .survey import _azi_on_reference

        def _survey_dict(s):
            if s is None:
                return None
            hdr = getattr(s, "header", None)
            # azimuth is RELATIVE to a north reference (grid/true/magnetic) — grid
            # and true differ by convergence, true and magnetic by declination
            # (date+location dependent). Serialise azi in the header's OWN
            # reference and record it, so the round-trip is frame-exact and never
            # silently reinterprets one reference as another.
            azi_ref = getattr(hdr, "azi_reference", "grid") if hdr else "grid"
            return {
                "md": list(np.asarray(s.md).tolist()),
                "inc": list(np.asarray(s.inc_rad).tolist()), "deg": False,
                "azi": list(np.asarray(_azi_on_reference(s, azi_ref)).tolist()),
                "azi_reference": azi_ref,
                # ``mag_model`` is DERIVED provenance (re-computed by the header
                # from the lookup), not a constructor arg -- exclude it like the
                # non-scalar ``mag_source`` already is, else it round-trips as an
                # unexpected SurveyHeader() kwarg.
                "header": {k: v for k, v in vars(hdr).items()
                           if not k.startswith("_") and k != "mag_model"
                           and isinstance(v, (str, int, float, bool,
                                              type(None)))} if hdr else None,
                "start_nev": list(np.asarray(s.start_nev).tolist()),
                "error_model": getattr(getattr(s, "header", None), "error_model", None),
            }

        nodes = []
        for n in self._nodes.values():
            d = {"type": type(n).__name__, "id": n.id, "name": n.name,
                 "parent_id": n.parent.id if getattr(n, "parent", None) else None}
            if isinstance(n, Site):
                d.update(crs=n.crs, convergence=n.convergence,
                         is_field_centre=n.is_field_centre, location=n.location)
            elif isinstance(n, Well):
                d.update(slot=n.slot, slot_radial_error=n.slot_radial_error,
                         wellhead_depth=n.wellhead_depth,
                         datum=_datum_dict(n.datum))
            elif isinstance(n, Wellbore):
                d.update(kickoff_md=n.kickoff_md, survey_date=n.survey_date,
                         tool_id=n.tool_id, geomag_model=n.geomag_model,
                         datum_realisation=n.datum_realisation,
                         survey=_survey_dict(n.survey))
            nodes.append(d)
        return {"welleng_hierarchy_version": 1, "nodes": nodes}

    @classmethod
    def from_dict(cls, data: dict) -> "WellNetwork":
        """Reconstruct a :class:`WellNetwork` from :meth:`to_dict` output.

        Rebuilds every entity, wires parents by id (recursively, so a child is
        built after its parent), and re-creates each wellbore's
        :class:`~welleng.survey.Survey` from the serialised md / inc / azi +
        header.

        Parameters
        ----------
        data : dict
            A dict in the shape produced by :meth:`to_dict`.

        Returns
        -------
        WellNetwork
            The reconstructed network.
        """
        from .survey import Survey
        net = cls()
        raw = {d["id"]: d for d in data["nodes"]}
        built: dict[str, _Node] = {}
        _classes = {"Organisation": Organisation, "Field": Field, "Site": Site,
                    "Well": Well, "Wellbore": Wellbore}

        def _build(nid):
            if nid in built:
                return built[nid]
            d = raw[nid]
            kind = d["type"]
            parent = _build(d["parent_id"]) if d.get("parent_id") else None
            if kind == "Site":
                n = Site(id=d["id"], name=d["name"], parent=parent, crs=d.get("crs"),
                         convergence=d.get("convergence"),
                         is_field_centre=d.get("is_field_centre", False),
                         location=tuple(d["location"]) if d.get("location") else None)
            elif kind == "Well":
                dm = d.get("datum")
                n = Well(id=d["id"], name=d["name"], parent=parent,
                         slot=tuple(d["slot"]) if d.get("slot") else None,
                         slot_radial_error=d.get("slot_radial_error"),
                         wellhead_depth=d.get("wellhead_depth"),
                         datum=_datum_from_dict(dm))
            elif kind == "Wellbore":
                sv = d.get("survey")
                survey = None
                if sv:
                    survey = Survey(
                        md=sv["md"], inc=sv["inc"], azi=sv["azi"],
                        deg=sv.get("deg", False),
                        header=(_survey_header_from_dict(sv["header"])
                                if sv.get("header") else None),
                                    start_nev=sv.get("start_nev", [0., 0., 0.]),
                                    error_model=sv.get("error_model"))
                n = Wellbore(id=d["id"], name=d["name"], parent=parent,
                             kickoff_md=d.get("kickoff_md"),
                             survey_date=d.get("survey_date"),
                             tool_id=d.get("tool_id"),
                             geomag_model=d.get("geomag_model"),
                             datum_realisation=d.get("datum_realisation"),
                             survey=survey)
            else:
                n = _classes[kind](id=d["id"], name=d["name"], parent=parent)
            built[nid] = n
            if isinstance(n, (Well, Wellbore)):
                net.add(n)
            else:
                net._nodes[n.id] = n
            return n

        for nid in raw:
            _build(nid)
        return net

    def save_json(self, path: str) -> None:
        """Save the model to a JSON file.

        Parameters
        ----------
        path : str
            Filesystem path to write the JSON to (overwritten if it exists).

        Returns
        -------
        None

        Examples
        --------
        >>> import os, tempfile
        >>> from welleng.hierarchy import Well, Wellbore, WellNetwork
        >>> net = WellNetwork()
        >>> well = Well(id='W1', name='W1')
        >>> _ = net.add(Wellbore(id='WB1', name='TopHole', parent=well))
        >>> path = os.path.join(tempfile.mkdtemp(), 'net.json')
        >>> net.save_json(path)
        >>> reloaded = WellNetwork.load_json(path)
        >>> [w.id for w in reloaded.roots()]
        ['WB1']
        """
        import json
        with open(path, "w") as f:
            json.dump(self.to_dict(), f, indent=2)

    @classmethod
    def load_json(cls, path: str) -> "WellNetwork":
        """Load a model from a JSON file.

        Parameters
        ----------
        path : str
            Filesystem path to a JSON file written by :meth:`save_json`.

        Returns
        -------
        WellNetwork
            The reconstructed network. See :meth:`save_json` for a round-trip
            example.
        """
        import json
        with open(path) as f:
            return cls.from_dict(json.load(f))

    # -- internals ---------------------------------------------------------- #
    def _wellbores(self) -> Iterator[Wellbore]:
        return (n for n in self._nodes.values() if isinstance(n, Wellbore))

    def _parent_id(self, id_: str) -> Optional[str]:
        return self._parents.get(id_)


def network_from_edm(reader, *, surveys: bool = False) -> WellNetwork:
    """Build a :class:`WellNetwork` from a parsed EDM/COMPASS export.

    Maps the EDM master-data spine indexed by
    :class:`welleng.exchange.edm_stream.EDMReader` onto the hierarchy
    entities and wires the wellbore forest (parent-wellbore sidetrack edges,
    root wellbores parented by their Well). All lengths are converted from
    the reader's source units (feet for the public Volve export) to metres
    at this boundary; angles arrive in degrees and convergence is stored in
    radians.

    The table -> entity mapping:

    ========================  =================================================
    EDM table                 Hierarchy entity
    ========================  =================================================
    ``CD_PROJECT``            :class:`Field` (``project_name``); also supplies
                              the site CRS (geo datum + zone) when derivable
    ``CD_SITE``               :class:`Site` (name, convergence [deg -> rad],
                              ``is_field_center``, map location [-> metres])
    ``CD_WELL``               :class:`Well` (name, slot ``(ns, ew)`` + radial
                              error, wellhead depth [-> metres])
    ``CD_DATUM``              :class:`Datum` on its Well (elevation
                              [-> metres]; the default datum is preferred)
    ``CD_WELLBORE``           :class:`Wellbore`; ``parent_wellbore_id`` is the
                              sidetrack edge, ``ko_md`` [-> metres] the
                              kickoff; root wellbores parent to their Well
    ========================  =================================================

    Parameters
    ----------
    reader : welleng.exchange.edm_stream.EDMReader
        An indexed EDM reader (or any object exposing the same ``projects``
        / ``sites`` / ``wells`` / ``datums`` / ``wellbores`` /
        ``source_units`` / ``survey()`` surface).
    surveys : bool, keyword-only, default False
        When ``True``, attach each wellbore's definitive ACTUAL survey
        (converted to metres, grid azimuth reference) via
        ``reader.survey(...)``. A wellbore whose survey is missing or fails
        to assemble is skipped with a :class:`UserWarning` — the import
        never aborts on a single wellbore. The default (``False``) builds
        the cheap structure-only network.

    Returns
    -------
    WellNetwork
        The assembled network: Field -> Site -> Well (+ Datum) -> Wellbore
        forest, with surveys attached when requested.

    Warns
    -----
    UserWarning
        Per wellbore whose survey cannot be assembled (``surveys=True``
        only), and per wellbore whose ``parent_wellbore_id`` cannot be
        resolved (it is rooted to its Well instead).
    """
    import warnings

    src = str(getattr(reader, "source_units", "feet")).lower()
    length = 0.3048 if src in ("feet", "ft") else 1.0

    def _f(row: dict, key: str) -> Optional[float]:
        v = row.get(key)
        if v in (None, ""):
            return None
        try:
            return float(v)
        except (TypeError, ValueError):
            return None

    # -- CD_PROJECT -> Field (+ derivable site CRS) ------------------------- #
    fields: dict[str, Field] = {}
    project_crs: dict[str, Optional[str]] = {}
    for pid, row in reader.projects.items():
        fields[pid] = Field(id=pid, name=row.get("project_name", pid))
        # Only the empirically-confirmed combination maps to an EPSG code;
        # anything else is left unset rather than guessed.
        if (row.get("geo_datum_id") == "ED50"
                and row.get("geo_zone_id") == "UTM-31N"):
            project_crs[pid] = "EPSG:23031"
        else:
            project_crs[pid] = None

    # -- CD_SITE -> Site ---------------------------------------------------- #
    sites: dict[str, Site] = {}
    for sid, row in reader.sites.items():
        conv = _f(row, "convergence")
        northing = _f(row, "geo_map_northing")
        easting = _f(row, "geo_map_easting")
        location = (
            (northing * length, easting * length)
            if northing is not None and easting is not None else None
        )
        sites[sid] = Site(
            id=sid,
            name=row.get("site_name", sid),
            parent=fields.get(row.get("project_id")),
            crs=project_crs.get(row.get("project_id")),
            convergence=None if conv is None else math.radians(conv),
            is_field_centre=row.get("is_field_center") == "Y",
            location=location,
        )

    # -- CD_WELL (+ CD_DATUM) -> Well --------------------------------------- #
    wells: dict[str, Well] = {}
    for wid, row in reader.wells.items():
        slot_ns, slot_ew = _f(row, "slot_ns"), _f(row, "slot_ew")
        slot = (
            (slot_ns * length, slot_ew * length)
            if slot_ns is not None and slot_ew is not None else None
        )
        radial = _f(row, "slot_radial_error")
        wellhead = _f(row, "wellhead_depth")
        # Prefer the well's default datum row; fall back to the first.
        datum = None
        datum_rows = reader.datums.get(wid, [])
        if datum_rows:
            row_d = next(
                (d for d in datum_rows if d.get("is_default") == "Y"),
                datum_rows[0],
            )
            elevation = _f(row_d, "datum_elevation")
            datum = Datum(
                name=row_d.get("datum_name", row_d.get("datum_id", "datum")),
                # An absent EDM datum elevation stays ABSENT. CD_DATUM quotes
                # elevation above MSL, so the frame is a schema fact here and
                # is stated; the NUMBER is not, and 0.0 would read as a
                # measured sea-level datum.
                elevation=None if elevation is None else elevation * length,
                reference="MSL",
            )
        wells[wid] = Well(
            id=wid,
            name=row.get("well_common_name", wid),
            parent=sites.get(row.get("site_id")),
            slot=slot,
            # An absent EDM slot uncertainty stays ABSENT. Converting it to
            # 0.0 here was the silent step: the export simply did not carry the
            # value, and a zero says the slot is exactly known.
            slot_radial_error=None if radial is None else radial * length,
            wellhead_depth=None if wellhead is None else wellhead * length,
            datum=datum,
        )

    # -- CD_WELLBORE -> Wellbore forest ------------------------------------- #
    net = WellNetwork()
    wellbores: dict[str, Wellbore] = {}
    for wbid, wb in reader.wellbores.items():
        ko_md = _f(wb.raw, "ko_md")
        wellbores[wbid] = Wellbore(
            id=wbid,
            name=wb.name,
            kickoff_md=None if ko_md is None else ko_md * length,
        )
    for wbid, wb in reader.wellbores.items():
        node = wellbores[wbid]
        pid = wb.parent_wellbore_id
        if pid == wbid:                      # self-reference guard
            pid = None
        if pid and pid in wellbores:
            node.parent = wellbores[pid]
        else:
            if pid:
                warnings.warn(
                    f"wellbore {wb.name!r}: parent wellbore id {pid!r} not "
                    "in the export; rooting it to its well",
                    stacklevel=2,
                )
            node.parent = wells.get(wb.well_id)
        net.add(node)

    # -- optional survey attachment ----------------------------------------- #
    if surveys:
        for wbid, node in wellbores.items():
            try:
                edm_survey = reader.survey(
                    wbid, kind="definitive", phase="ACTUAL"
                )
                node.survey = edm_survey.to_welleng(
                    units="meters", azi_reference="grid"
                )
            except Exception as exc:
                warnings.warn(
                    f"wellbore {node.name!r}: no definitive survey attached "
                    f"({exc})",
                    stacklevel=2,
                )

    # register any well/site/field that has no wellbore (net.add only walks
    # ancestors of added wellbores)
    for entity in (*fields.values(), *sites.values(), *wells.values()):
        net._nodes.setdefault(entity.id, entity)
    return net


def _datum_dict(datum: Optional[Datum]) -> Optional[dict]:
    """JSON-safe dict for a :class:`Datum`, realisation chain included."""
    if datum is None:
        return None
    return {
        "name": datum.name,
        "elevation": datum.elevation,
        "reference": datum.reference,
        "realisations": [
            {"id": r.id, "date": r.date, "document": r.document,
             "shift": list(r.shift), "radial_error": r.radial_error,
             "supersedes": r.supersedes}
            for r in datum.realisations
        ],
    }


def _survey_header_from_dict(d: dict):
    """Rebuild a ``SurveyHeader`` from a serialised one, tolerating extras.

    A header serialises its whole ``__dict__``, so splatting that back into the
    constructor makes the SERIALISED FORM the constructor signature: any
    attribute added later -- derived, cached, or a provenance flag -- breaks
    every round trip of every previously written file. Filtering to the
    declared parameters is the same rule the NLOG models follow for a payload
    we do not control: keep what you understand, do not choke on the rest.
    """
    import inspect

    from .survey import SurveyHeader

    allowed = set(inspect.signature(SurveyHeader.__init__).parameters) - {"self"}
    # a header holds its angles in radians, and so does its serialised form
    return SurveyHeader(
        **{"deg": False, **{k: v for k, v in d.items() if k in allowed}})


def _datum_from_dict(dm: Optional[dict]) -> Optional[Datum]:
    """Rebuild a :class:`Datum` (+ its realisation chain) from a dict."""
    if not dm:
        return None
    # No defaults: a round trip through a dict that omits these must not
    # invent a sea-level datum (see Datum.elevation).
    datum = Datum(name=dm["name"], elevation=dm.get("elevation"),
                  reference=dm.get("reference"))
    for r in dm.get("realisations", []):
        datum.add_realisation(DatumRealisation(
            id=r["id"], date=r.get("date"), document=r.get("document"),
            shift=tuple(r.get("shift", (0.0, 0.0, 0.0))),
            radial_error=r.get("radial_error"),
            supersedes=r.get("supersedes"),
        ))
    return datum
