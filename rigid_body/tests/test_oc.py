import pytest

import oc
from conftest import DT


@pytest.mark.parametrize("name", ["A", "B"])
def test_kww_fit(data_file, name):
    tau, C = oc.oc_data(data_file(name), dt=DT)
    beta, tau_r, _ = oc.oc_fit(tau, C)
    print(f"{name}: beta = {beta:.4f}, tau_r = {tau_r:.4g}")
    assert abs(beta - 1) <= 0.05
    assert abs(tau_r - 200) <= 0.15 * 200
