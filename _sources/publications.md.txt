# Publications

Peer-adjacent open research published alongside `welleng` by Jonathan Corcutt
(Corcutt Beheer B.V., Wassenaar, Netherlands;
[ORCID 0009-0008-1953-7760](https://orcid.org/0009-0008-1953-7760)). Each paper is
openly deposited with a citable DOI. For how to cite the software and these papers, see
[CITATIONS.md](https://github.com/jonnymaserati/welleng/blob/main/CITATIONS.md).

The `welleng` software itself has a permanent concept DOI:
[10.5281/zenodo.20968887](https://doi.org/10.5281/zenodo.20968887).

---

## An Open, Vectorized Closed-Form Solver for the 3D Curve-Hold-Curve Point-to-Target Problem

Jonathan Corcutt (2026). **DOI: [10.5281/zenodo.21130978](https://doi.org/10.5281/zenodo.21130978)**.

The curve-hold-curve (circle-line-circle, CLC) point-to-target problem — connecting a
start station to a target station with two circular arcs joined by a straight tangent
under a dogleg-severity limit — is the core construction in directional-drilling
trajectory planning. This paper gives an open, vectorized closed-form solver (correcting
the degree-10 resultant polynomial), together with a maximum-radius / landing / radius-sweep
toolkit and a validated reference implementation.

*Keywords: directional drilling, well trajectory, curve-hold-curve, Dubins path, minimum
curvature, closed-form solver, dogleg severity, path planning.*

---

## Reproducing the ISCWSA Gyro Error-Model Test Cases

Jonathan Corcutt (2026). **DOI: [10.5281/zenodo.20940514](https://doi.org/10.5281/zenodo.20940514)**.

The ISCWSA gyro error model (Torkildsen et al., SPE 90408, 2004; Rev 5.13, 2023) is the
industry framework for the positional uncertainty of gyro-surveyed wellbores. This paper
reproduces its published test cases (SPE 90408 Appendix E), documents implementation
clarifications and reference-data inconsistencies, and provides an open-source reference
implementation validated against the standard wells.

*Keywords: wellbore position uncertainty, gyro survey, ISCWSA error model, SPE 90408,
covariance, directional surveying, MWD, reference implementation.*

---

## Making the Exact Wellbore Anti-Collision Boundary Practical

Jonathan Corcutt (2026). **DOI: [10.5281/zenodo.20976871](https://doi.org/10.5281/zenodo.20976871)**.

Wellbore anti-collision is governed by the ISCWSA separation rule (Sawaryn et al.,
SPE-187073-MS), which is conservative by construction. This paper presents an efficient,
validated, open implementation of the exact combined-ellipsoid boundary (a mesh-free
analytic Mahalanobis clearance), and quantifies the cost of the separation-rule
approximation — usable as a fast broadphase filter ahead of exact narrowphase checks.

*Keywords: anti-collision, wellbore clearance, separation factor, ISCWSA, Mahalanobis
distance, collision avoidance, uncertainty ellipsoid, directional drilling.*

---

## A Note on the Well Trajectory Tortuosity Index

Jonathan Corcutt (2026). **DOI: [10.5281/zenodo.21206270](https://doi.org/10.5281/zenodo.21206270)**.

The Tortuosity Index (TI), a geometric well-trajectory quality metric, is conventionally
combined across the inclination and azimuth domains as a root-sum-of-squares. This note
shows that combination is not well-posed — the arc- and chord-length terms are the full
three-dimensional quantities in both domain sums, so any curve turn detected in both is
double-counted, over-stating tortuosity by up to √2. It gives the corrected 3D computation
(sectionizing by curve-turn-plane continuity, capturing torsion) and a dimensionless
*Modified* Tortuosity Index, both validated against a closed-form solution, invariants, and
the ISCWSA standard wells in open-source tests.

*Keywords: tortuosity index, well trajectory, directional drilling, wellbore quality,
minimum curvature, modified tortuosity index, torque and drag, KPI.*

---

## Kick Tolerance over the Whole Path of the Bubble: Derivation and Comparison with Published Methods

Jonathan Corcutt (2026). **DOI: [10.5281/zenodo.21412387](https://doi.org/10.5281/zenodo.21412387)**.

Kick tolerance is the largest influx that a well can take and still circulate out without
breaking the formation anywhere in the open hole. The paper derives it for a single bubble
of gas, first in closed form with the bubble at the casing shoe, then for every position of
the bubble on its way up, because the depth that breaks is not always where the gas is. It
shows how the hole geometry, the inclination and the gas temperature move the answer,
compares the results with three published methods, and gives ten test wells with their
results.

*Keywords: kick tolerance, well control, gas kick, influx, gas migration, MAASP, well design, casing design, pore pressure, fracture pressure, real gas, directional drilling.*

---

## The ISCWSA Extended-Course-Length Error as an Own-Only Angle Error

Jonathan Corcutt (2026). **DOI: [10.5281/zenodo.21901641](https://doi.org/10.5281/zenodo.21901641)**.

The ISCWSA extended-course-length (XCL) term was recast in 2018 as a position-direct
term outside the standard weighting-function machinery. This paper shows that the angle-error
form, propagated own-only (attributed to the preceding interval with no forward coupling),
reproduces the position-direct covariance, is consistent with Monte Carlo sampling, and
returns XCL to a self-contained error-model formula with a one-field OSDU schema change.

*Keywords: ISCWSA, extended course length, XCL, wellbore position uncertainty, survey error model, minimum curvature, OSDU, Monte Carlo.*

---

## Survey Resolution Bounds Trajectory-Derived Fidelity

Jonathan Corcutt (2026). **DOI: [10.5281/zenodo.21906319](https://doi.org/10.5281/zenodo.21906319)**.

A denser survey or a higher-order mechanical model is intuitively expected to give a
more accurate well. Working through survey-interval error, interpolation, tortuosity,
covariance propagation and tiered torque and drag, this note finds that fidelity is bounded
by the resolution of the survey, set by the bending wavelength of the near-bit assembly, not
by survey frequency below that resolution or by model order. It records the corrections made
against the primary literature on the way.

*Keywords: wellbore position uncertainty, survey interval, extended course length, torque and drag, micro-tortuosity, minimum curvature, survey resolution.*

---

## Combining and Forward-Carrying Overlapping Wellbore Surveys

Jonathan Corcutt (2026). **DOI: [10.5281/zenodo.22080773](https://doi.org/10.5281/zenodo.22080773)**.

Overlapping surveys are combined with the best linear unbiased estimator on the interior
covariance, so the result is continuous in measured depth, and an MWD run's systematic error
is conditioned on an overlapping gyro and carried into the section below. The whole well is
also treated as one block covariance with cross-station correlation, so conditioning on a
single station tightens the whole run. Demonstrated end to end on public Volve data.

*Keywords: wellbore surveying, position uncertainty, survey combination, overlapping surveys, MWD, gyroscopic survey, BLUE, covariance fusion, Volve.*

---

## An Exact Continuous Interior Ellipse of Uncertainty for Minimum-Curvature Wellbore Surveys

Jonathan Corcutt (2026). **DOI: [10.5281/zenodo.22232546](https://doi.org/10.5281/zenodo.22232546)**.

The ISCWSA/OWSG error model defines the position covariance at survey stations. This
paper propagates each error source onto the arc between stations through the partial-leg
Jacobian, giving a closed-form covariance that is exact at the stations and continuous
between them, validated against an interpolated-position Monte Carlo oracle. Version 1.1
states the basis precisely: the partial-leg step is the error model's balanced-tangential
one, so the covariance is exact on that basis, and its rate of change jumps at each station.

*Keywords: wellbore position uncertainty, ellipse of uncertainty, minimum curvature, covariance propagation, anti-collision, separation factor, ISCWSA, Monte Carlo.*

---

## Relative Position Uncertainty at a Wellbore Side-Track

Jonathan Corcutt (2026). **DOI: [10.5281/zenodo.24721737](https://doi.org/10.5281/zenodo.24721737)**.

A side-track shares every survey error with its parent down to the kick-off point, and
anti-collision between them needs their relative covariance. This paper writes the
recommended practice's two treatments, and a third implied by an industry test set, as
equations: covariance subtraction is not a valid covariance in general, while shared draws
keep the correlation of the common survey history and are realizable. It treats a kick-off
point between survey stations and an uncertain kick-off depth.

*Keywords: wellbore survey, position uncertainty, side-track, relative covariance, anti-collision, ISCWSA error model, Monte Carlo.*

---

## Aggregating Wellbore Collision Probability Along the Hole

Jonathan Corcutt (2026). **DOI: [10.5281/zenodo.24876928](https://doi.org/10.5281/zenodo.24876928)**.

Summed along the reference well without a length weight, published point-to-segment
collision probabilities have no limit as the step shrinks. This paper gives an aggregation
over the pass that samples once per ISCWSA error source on minimum-curvature arcs, of which
both published methods are limiting cases, and a closed form for one pass that needs no
draws. Read through Laplace's method, the minimum separation factor becomes a probability:
on 55 ISCWSA pairs, to about a factor of two from the separation factor alone and about
0.02 decades with the covariance at the pass. Reference values for the eleven ISCWSA
clearance scenarios are deposited.

*Keywords: wellbore collision probability, anti-collision, separation factor, survey uncertainty, ISCWSA error model, Monte Carlo, first passage, Laplace's method.*

---

## Minimum-Curvature Position Sensitivities for the Wellbore Survey Error Model

Jonathan Corcutt (2026). **DOI: [10.5281/zenodo.24721741](https://doi.org/10.5281/zenodo.24721741)**.

The survey error model maps each error source into position through balanced-tangential
sensitivities, while the position itself is computed by minimum curvature. This paper derives
the minimum-curvature sensitivities in closed form: the balanced-tangential sensitivity scaled
by the ratio factor plus one correction term along the chord. The difference is first order in
the dogleg per course, amplified near vertical and near horizontal.

*Keywords: wellbore survey, position uncertainty, ISCWSA error model, minimum curvature, balanced tangential, covariance, Monte Carlo.*

---

## The ISCWSA Error Model Without Singularities

Jonathan Corcutt (2026). **DOI: [10.5281/zenodo.25072984](https://doi.org/10.5281/zenodo.25072984)**.

Several weighting functions of the ISCWSA error model divide by the sine of the inclination,
so the model carries separate vertical forms and a vertical threshold. This paper writes every
error term as a small rotation of the borehole frame, so one expression holds at every
inclination and the published vertical forms are its limits. Station covariances reproduce the
ISCWSA example workbooks to within 3.2e-15 of each term's largest value. One published rule
remains a discontinuity, for which the paper proposes a continuous form.

*Keywords: wellbore position uncertainty, ISCWSA error model, weighting functions, near-vertical
wells, borehole frame, covariance, Monte Carlo.*
