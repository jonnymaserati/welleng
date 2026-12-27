"""The Volve kick tolerance example imports and runs on its shipped data."""
import runpy
from pathlib import Path

EXAMPLE = Path(__file__).resolve().parents[1] / "examples" / "kick_tolerance_volve.py"


def test_the_volve_example_runs(capsys):
    runpy.run_path(str(EXAMPLE), run_name="__main__")
    out = capsys.readouterr().out
    assert "kick tolerance" in out and "bbl" in out
