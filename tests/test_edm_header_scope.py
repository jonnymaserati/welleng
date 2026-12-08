# ruff: noqa: E501  (EDM XML fixture rows are kept one row per line)
"""EDM survey header ids are scoped by well and wellbore.

EDM reuses a survey header id across wellbores: a sidetrack carries copies of
its parent's surveys under the same ids (Volve well 19: raw header ``YlBNK`` in
five wellbores, ``m19dv`` in three), and a raw and a definitive header may share
one. Headers, their stations and program intervals are read per (well,
wellbore, id); a reference from one row to a header is resolved in the
wellbore the row names (``tie_wellbore_id``, else its own), then up its
sidetrack chain, then its well, then the file.
"""
import os

import pytest

from welleng.exchange.edm_stream import EDMReader

VOLVE = os.path.join(os.path.dirname(__file__), "..", "data", "Volve.xml")

# GitHub #353: one header id "H" in three scopes, plus a definitive "H".
SHARED_ID = """<?xml version="1.0" encoding="UTF-8"?>
<export>
  <CD_WELL well_id="W1" well_name="Well1"/>
  <CD_WELL well_id="W2" well_name="Well2"/>
  <CD_WELLBORE well_id="W1" wellbore_id="B1" wellbore_name="Actual"/>
  <CD_WELLBORE well_id="W1" wellbore_id="B2" wellbore_name="Plan"/>
  <CD_WELLBORE well_id="W2" wellbore_id="B1" wellbore_name="Other"/>
  <CD_SURVEY_HEADER well_id="W1" wellbore_id="B1" survey_header_id="H" phase="ACTUAL"/>
  <CD_SURVEY_HEADER well_id="W1" wellbore_id="B2" survey_header_id="H" phase="PLAN"/>
  <CD_SURVEY_HEADER well_id="W2" wellbore_id="B1" survey_header_id="H" phase="ACTUAL"/>
  <CD_DEFINITIVE_SURVEY_HEADER well_id="W1" wellbore_id="B1" def_survey_header_id="H" phase="ACTUAL"/>
  <CD_SURVEY_STATION well_id="W1" wellbore_id="B1" survey_header_id="H" md="100" inclination="90" azimuth="90"/>
  <CD_SURVEY_STATION well_id="W1" wellbore_id="B2" survey_header_id="H" md="0" inclination="0" azimuth="0"/>
  <CD_SURVEY_STATION well_id="W2" wellbore_id="B1" survey_header_id="H" md="700" inclination="30" azimuth="45"/>
  <CD_DEFINITIVE_SURVEY_STATION well_id="W1" wellbore_id="B1" def_survey_header_id="H" md="0" inclination="90" azimuth="90"/>
  <CD_DEFINITIVE_SURVEY_STATION well_id="W1" wellbore_id="B1" def_survey_header_id="H" md="100" inclination="90" azimuth="90"/>
</export>"""

# A sidetrack of a sidetrack: WB2 (from WB1, from WB0). WB1 carries a copy of
# WB0's raw survey "S0"; WB2's program runs "S0" and "S1", and its definitive
# survey ties on to "S1" in WB1.
CHAIN = """<?xml version="1.0" encoding="UTF-8"?>
<export>
  <CD_WELL well_id="W" well_common_name="Well"/>
  <CD_WELLBORE well_id="W" wellbore_id="WB0" wellbore_name="main"/>
  <CD_WELLBORE well_id="W" wellbore_id="WB1" wellbore_name="ST1" parent_wellbore_id="WB0"/>
  <CD_WELLBORE well_id="W" wellbore_id="WB2" wellbore_name="ST2" parent_wellbore_id="WB1"/>
  <CD_SURVEY_TOOL survey_tool_id="T0" tool_name="MWD"/>
  <CD_SURVEY_TOOL survey_tool_id="T1" tool_name="GYRO"/>
  <CD_SURVEY_HEADER well_id="W" wellbore_id="WB0" survey_header_id="S0" phase="ACTUAL" survey_tool_id="T0"/>
  <CD_SURVEY_HEADER well_id="W" wellbore_id="WB1" survey_header_id="S0" phase="ACTUAL" survey_tool_id="T1"/>
  <CD_SURVEY_HEADER well_id="W" wellbore_id="WB1" survey_header_id="S1" phase="ACTUAL" survey_tool_id="T1"/>
  <CD_SURVEY_STATION well_id="W" wellbore_id="WB0" survey_header_id="S0" md="0" inclination="0" azimuth="0"/>
  <CD_SURVEY_STATION well_id="W" wellbore_id="WB0" survey_header_id="S0" md="100" inclination="1" azimuth="0"/>
  <CD_SURVEY_STATION well_id="W" wellbore_id="WB1" survey_header_id="S0" md="0" inclination="0" azimuth="0"/>
  <CD_SURVEY_STATION well_id="W" wellbore_id="WB1" survey_header_id="S1" md="150" inclination="5" azimuth="10"/>
  <CD_DEFINITIVE_SURVEY_HEADER well_id="W" wellbore_id="WB2" def_survey_header_id="D2" phase="ACTUAL" tie_survey_header_id="S1" tie_wellbore_id="WB1"/>
  <CD_DEFINITIVE_SURVEY_STATION well_id="W" wellbore_id="WB2" def_survey_header_id="D2" md="200" inclination="9" azimuth="20"/>
  <CD_SURVEY_PROGRAM well_id="W" wellbore_id="WB2" def_survey_header_id="D2" survey_header_id="S0" md_top="0" md_base="100" sequence_no="0"/>
  <CD_SURVEY_PROGRAM well_id="W" wellbore_id="WB2" def_survey_header_id="D2" survey_header_id="S1" md_top="100" md_base="250" sequence_no="1"/>
</export>"""


def _reader(tmp_path, xml):
    f = tmp_path / "edm.xml"
    f.write_text(xml)
    return EDMReader(str(f), source_units="feet", with_tool_terms=False)


def test_header_id_selects_within_the_wellbore_and_kind(tmp_path):
    """GitHub #353: survey("B2", kind="raw", header_id="H") returned W1/B1's
    definitive survey."""
    r = _reader(tmp_path, SHARED_ID)
    s = r.survey("B2", kind="raw", phase=None, header_id="H")
    assert (s.header.wellbore_id, s.header.kind) == ("B2", "raw")
    assert [x.md for x in s.stations] == [0.0]


def test_station_counts_are_per_scope(tmp_path):
    """Every header of the shared id counts its own stations (the raw ones
    read 0 before)."""
    r = _reader(tmp_path, SHARED_ID)
    counts = sorted((h.well_id, h.wellbore_id, h.kind, h.n_stations)
                    for h in r.survey_headers(kind=None))
    assert counts == [
        ("W1", "B1", "definitive", 2), ("W1", "B1", "raw", 1),
        ("W1", "B2", "raw", 1), ("W2", "B1", "raw", 1),
    ]


def test_a_wellbore_id_used_by_two_wells_is_refused_by_id(tmp_path):
    r = _reader(tmp_path, SHARED_ID)
    with pytest.raises(LookupError, match="more than one well"):
        r.survey("B1", kind="raw", phase=None, header_id="H")


def test_a_bare_header_id_shared_by_wellbores_is_refused(tmp_path):
    r = _reader(tmp_path, SHARED_ID)
    with pytest.raises(LookupError, match="ambiguous"):
        r.tie_chain("H")


def test_references_resolve_up_the_sidetrack_chain(tmp_path):
    """WB2's program runs "S0", which WB0 and WB1 (its copy) both hold: the
    nearest wellbore up WB2's chain, WB1, is the one meant, and its tool is
    the interval's fallback tool. The tie follows tie_wellbore_id."""
    r = _reader(tmp_path, CHAIN)
    assert [iv.tool.tool_id for iv in r.programs["D2"]] == ["T1", "T1"]
    runs = [x for x in r.survey_runs() if x.wellbore_id == "WB1"]
    assert [x.survey_tool_id for x in runs] == ["T1", "T1"]
    d2 = r.survey_headers("ST2")[0]
    chain = r.tie_chain(d2)
    assert [(h.wellbore_id, h.header_id) for h in chain] == [
        ("WB1", "S1"), ("WB2", "D2")]
    assert [h.n_stations for h in r.survey_headers("main", kind="raw")] == [2]
    assert sorted(h.n_stations for h in r.survey_headers("ST1", kind="raw")) == [1, 1]


def test_a_program_row_runs_the_header_in_its_tie_wellbore(tmp_path):
    """A program row names its survey under its tie_wellbore_id: here WB2's
    row ties "S0" to WB0, although WB1 (nearer up the chain) holds a copy."""
    xml = CHAIN.replace(
        'def_survey_header_id="D2" survey_header_id="S0"',
        'def_survey_header_id="D2" tie_wellbore_id="WB0" survey_header_id="S0"')
    r = _reader(tmp_path, xml)
    assert [iv.tool.tool_id for iv in r.programs["D2"]] == ["T0", "T1"]


def test_volve_program_rows_resolve_in_their_tie_wellbore():
    """Every Volve program row's survey is the one under its tie wellbore
    (resolving from the row's own wellbore picked another copy on 7 rows)."""
    r = EDMReader(VOLVE)
    rows = [iv for ivs in r.programs.values() for iv in ivs]
    assert len(rows) == 332
    for iv in rows:
        h = r._program_header(iv)
        assert h is not None
        assert h.wellbore_id == (iv.tie_wellbore_id or iv.wellbore_id)


def test_volve_shared_raw_ids_keep_their_own_stations():
    """Volve well 19: raw header YlBNK is in five wellbores and m19dv in three.
    Their stations were pooled on one header each (505 and 124), the others
    reading 0."""
    r = EDMReader(VOLVE)
    got = {}
    for h in r.survey_headers(kind="raw"):
        if h.header_id in ("YlBNK", "m19dv"):
            got[(h.header_id, r.wellbores[h.wellbore_id].name)] = h.n_stations
    assert got == {
        ("YlBNK", "19 B"): 35, ("YlBNK", "19 SR"): 342, ("YlBNK", "19 A"): 54,
        ("YlBNK", "19 S"): 62, ("YlBNK", "19 BT2"): 12,
        ("m19dv", "19 SR"): 36, ("m19dv", "19 A"): 51, ("m19dv", "19 BT2"): 37,
    }
    s = r.survey("19 BT2", kind="raw", phase=None, header_id="YlBNK")
    assert len(s.stations) == 12
