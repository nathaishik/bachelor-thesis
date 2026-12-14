import sys
from pathlib import Path

import pytest

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))

DT = 0.01  # one frame = 1000 steps * 0.01 = 10 time units


@pytest.fixture(scope="session")
def data_file():
    def path(name):
        p = ROOT / f"synthetic_msd_{name}.lammpstrj"
        assert p.exists(), f"missing test data {p}"
        return str(p)
    return path
