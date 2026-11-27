import sys
from pathlib import Path

import pytest

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))

SYSTEMS = ["t4l_benzene", "mdm2_pip2_5ns"]


def have(name):
    return (ROOT / "data" / name / "manifest.json").exists()


@pytest.fixture(scope="session", params=[s for s in SYSTEMS if have(s)] or [pytest.param(None, marks=pytest.mark.skip("no recorded data"))])
def system(request):
    from fera import System, load
    return System(load(ROOT / "data" / request.param))
