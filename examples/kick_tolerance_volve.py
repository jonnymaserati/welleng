"""Gas kick tolerance on one plan of Volve well F-13.

Solves for the largest single gas influx that can be circulated out of the
12-1/4 in hole section of Volve F-13 without the imposed pressure reaching
the fracture pressure anywhere in the open hole, and reports where it binds.

Data: one plan of wellbore 0OL2SUGd7c, "F-13 Main field rev#5", shipped
as ``examples/data/volve_f13_kick_tolerance.npz`` and built from the Volve
EDM export by ``scripts/build_volve_f13_kick_tolerance.py`` (fracture, pore
and geothermal groups, definitive survey and casing of that one plan). Used under Equinor's "Terms and conditions for licence to data,
Volve"; credit Equinor and the former Volve licence partners.

Assumptions of this example (not in the data):
  * kick at TD with 0.5 ppg kick intensity over the mud weight (the
    convention of Santos et al., SPE-140113-MS: the plan's pore pressure at
    TD is below the mud weight);
  * 5 in drill pipe in the hole;
  * methane influx (Hall-Yarborough), circulated: isothermal at the
    bottom-hole temperature from the plan's geothermal gradient.

Run:  python examples/kick_tolerance_volve.py
"""
from __future__ import annotations

import os

import numpy as np

from welleng.kick_tolerance import WellSection, analytical_kick_tolerance
from welleng.kick_tolerance.migration import ppg_to_psi
from welleng.survey import Survey, SurveyHeader
from welleng.units import temperature, to

HERE = os.path.dirname(__file__)
NPZ = os.path.join(HERE, "data", "volve_f13_kick_tolerance.npz")
DP_OD_IN = 5.0
KICK_INTENSITY_PPG = 0.5


def main() -> None:
    d = np.load(NPZ)
    md, tvd = d["survey_md"], d["survey_tvd"]
    survey = Survey(md=md, inc=d["survey_inc"], azi=d["survey_azi"],
                    start_nev=[0.0, 0.0, float(tvd[0])], unit="feet",
                    header=SurveyHeader(depth_unit="feet"))
    shoe_md, td_md = float(d["shoe_md"]), float(d["td_md"])

    def tvd_at(m):
        return float(survey.interpolate_md(m).pos_nev[2])

    cap_cased = (float(d["casing_id_in"]) ** 2 - DP_OD_IN ** 2) / 1029.4
    cap_open = (float(d["hole_in"]) ** 2 - DP_OD_IN ** 2) / 1029.4
    stations = [shoe_md] + [float(m) for m in md if shoe_md < m < td_md] + [td_md]
    sections = [WellSection(0.0, tvd_at(shoe_md), cap_cased, False)]
    for a, b in zip(stations, stations[1:]):
        sections.append(WellSection(tvd_at(a), tvd_at(b), cap_open, True,
                                    top_md=a, bottom_md=b))

    td_tvd = tvd_at(td_md)
    pp = (d["pp_tvd"], d["pp_ppg"])
    fp = (d["fp_tvd"], d["fp_ppg"])
    pp_td = float(np.interp(td_tvd, *pp))            # tabulated EMW at TD
    mud = float(d["mud_ppg"])
    bhp = float(ppg_to_psi(mud + KICK_INTENSITY_PPG, td_tvd))
    dz = td_tvd - float(d["temp_reference_tvd"])
    bht_degf = float(d["temp_reference_degf"] + d["temp_gradient_degf_per_ft"] * dz)
    bht_r = to(temperature(bht_degf, "degF"), "degR")

    r = analytical_kick_tolerance(
        sections, pp, fp, bhp_psi=bhp, rho_mud_ppg=mud,
        gas_bh_state=(None, bht_r, None, None), gas_density_mode="exact",
        case="drill")

    print(f"Volve F-13 ({d['wellbore_id']}), scenario {d['scenario']}")
    print(f"  13-5/8 in shoe MD {shoe_md:.1f} ft (TVD {sections[0].bottom_tvd:.1f}),"
          f" TD MD {td_md:.1f} ft (TVD {td_tvd:.1f})")
    print(f"  mud {mud:.2f} ppg (+{KICK_INTENSITY_PPG} ppg kick intensity: BHP "
          f"{bhp:.0f} psi); plan pore at TD {pp_td:.2f} ppg; BHT {bht_degf:.1f} degF")
    if r.already_fractured:
        print("  the mud column alone meets the fracture pressure:",
              r.breakpoints["note"])
        return
    print(f"  kick tolerance {r.max_influx_bbl:.2f} bbl, binding at TVD "
          f"{r.binding_depth_tvd:.1f} ft"
          + ("  (open hole not limiting)" if r.open_hole_unconstrained else ""))


if __name__ == "__main__":
    main()
