"""Build examples/data/volve_f13_kick_tolerance.npz from the Volve EDM export.

One plan of Volve well F-13 (wellbore 0OL2SUGd7c), the "F-13 Main field
rev#5" plan: its fracture gradient group (yKsoj), pore pressure group
(9lVcC), geothermal gradient group (e99HH) and definitive survey (Hu6nX),
with the 12-1/4 in hole section of hole section group 1CoHl: 13-5/8 in
casing shoe at 9111.2 ft MD, drilled to the 9-7/8 in liner shoe at
11007.5 ft MD (hole section group JJJgC).

Mud: the case's fluid is named "1.45sg Enviromul"; its stored density field
(1.6176) is not a value in ppg, so the mud weight is taken from the name,
1.45 sg.

Data: the Volve data set, used under Equinor's "Terms and conditions for
licence to data, Volve". Credit: Equinor and the former Volve licence
partners, ExxonMobil Exploration & Production Norway AS and Bayerngas Norge AS.

Run:  python scripts/build_volve_f13_kick_tolerance.py data/Volve.xml
"""
from __future__ import annotations

import sys
from pathlib import Path

import numpy as np

from welleng.exchange.edm_stream import EDMReader
from welleng.units import mud_weight, to

WELLBORE = "0OL2SUGd7c"
FRAC, PORE, TEMP, SURVEY = "yKsoj", "9lVcC", "e99HH", "Hu6nX"
SHOE_MD, TD_MD = 9111.2, 11007.5        # ft, 13-5/8 in shoe and 9-7/8 in liner shoe
HOLE_IN, CASING_ID_IN = 12.25, 12.375   # hole section group 1CoHl
MUD_PPG = to(mud_weight(1.45, "sg"), "ppg")   # 1.45 sg, from the fluid name
OUT = (Path(__file__).resolve().parents[1] / "examples" / "data"
       / "volve_f13_kick_tolerance.npz")


def _one(profiles, group_id):
    (p,) = [p for p in profiles if p.group_id == group_id]
    return p


def main(xml: str) -> None:
    r = EDMReader(xml, source_units="feet", with_geopressure=True,
                  with_tool_terms=False)
    fp = _one(r.frac_gradient(WELLBORE, latest=False), FRAC)
    pp = _one(r.pore_pressure(WELLBORE, latest=False), PORE)
    tg = _one(r.temperature(WELLBORE, latest=False), TEMP)
    st = r.survey(WELLBORE, kind="definitive", phase=None, header_id=SURVEY).stations
    md = np.array([s.md for s in st])
    tvd = np.array([s.tvd for s in st])
    inc = np.array([s.inc for s in st])
    azi = np.array([s.azi for s in st])
    for p in (fp, pp):
        u, n = np.unique(p.tvd, return_counts=True)
        assert (n == 1).all(), f"{p.group_id}: repeated depths"
    np.savez(
        OUT,
        wellbore_id=WELLBORE, scenario="F-13 Main field rev#5",
        fp_group=FRAC, pp_group=PORE, temp_group=TEMP, survey_header=SURVEY,
        fp_tvd=fp.tvd, fp_ppg=fp.emw, pp_tvd=pp.tvd, pp_ppg=pp.emw,
        survey_md=md, survey_tvd=tvd, survey_inc=inc, survey_azi=azi,
        shoe_md=SHOE_MD, td_md=TD_MD, hole_in=HOLE_IN, casing_id_in=CASING_ID_IN,
        mud_ppg=MUD_PPG,
        temp_gradient_degf_per_ft=tg.gradient, temp_reference_tvd=tg.reference_tvd,
        temp_reference_degf=tg.reference_value,
        source="Volve EDM export (data/Volve.xml), under Equinor's Terms and "
               "conditions for licence to data, Volve; credit Equinor and the former "
               "Volve licence partners",
    )
    print(f"wrote {OUT}: {len(fp.tvd)} fracture, {len(pp.tvd)} pore, "
          f"{len(md)} stations")


if __name__ == "__main__":
    main(sys.argv[1] if len(sys.argv) > 1 else "data/Volve.xml")
