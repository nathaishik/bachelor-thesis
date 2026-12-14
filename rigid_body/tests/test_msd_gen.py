import numpy as np
import pytest

import msd_gen
from conftest import DT

# reference values measured from the unwrapped data
REF = {
    "A": dict(alpha=[2.0, 0.52, 1.0], tau_c=[100.0, 1500.0]),
    "B": dict(alpha=[2.0, 1.42, 0.57], tau_c=[80.0, 1500.0]),
}

_cache = {}


def result(data_file, name):
    """Run the analysis once per file with DEFAULT settings."""
    if name not in _cache:
        _cache[name] = msd_gen.run(data_file(name), dt=DT)
    return _cache[name]


# ------------------------------------------------------------ unit tests

def test_drop_irregular_start():
    steps = np.array([0, 100999, 101999, 102999, 103999])
    u = np.arange(5)[:, None, None] * np.ones((5, 2, 2))
    u2, dstep = msd_gen.drop_irregular_start(steps, u)
    assert dstep == 1000
    assert len(u2) == 4 and u2[0, 0, 0] == 1


def test_jackknife_closed_form_matches_explicit_loop():
    rng = np.random.default_rng(0)
    lags = msd_gen.log_lags(500, 8)
    lntau = np.log(lags.astype(float))
    samples = np.exp(rng.normal(size=(len(lags), 20))) * lags[:, None] ** 1.3
    _, _, sigma = msd_gen.jackknife_alpha(lntau, samples)
    n = samples.shape[1]
    aj = np.array([msd_gen.local_slope(lntau, np.delete(samples, j, axis=1).mean(axis=1))
                   for j in range(n)])
    ref = np.sqrt((n - 1) / n * ((aj - aj.mean(axis=0)) ** 2).sum(axis=0))
    np.testing.assert_allclose(sigma, ref, rtol=1e-10)


def test_find_plateaus_bookkeeping():
    # alpha = 2 then 1, with a 2-bin tanh crossover; 10 bins/decade
    lntau = np.log(np.geomspace(1, 1e4, 41))
    alpha = 1.5 + 0.5 * np.tanh(-(lntau - np.log(100)) * 3)
    runs = msd_gen.find_plateaus(lntau, alpha, kappa_tol=0.2, min_decades=0.4, merge_tol=0.1)
    assert len(runs) == 2
    (s0, e0), (s1, e1) = runs
    assert s0 == 0 and e1 == len(alpha)          # first and last bin included
    assert alpha[e0 - 1] > 1.9 and alpha[s1] < 1.1


# ------------------------------------------------------------ acceptance

@pytest.mark.parametrize("name", ["A", "B"])
def test_three_plateaus(data_file, name):
    res = result(data_file, name)
    msd_gen.print_report(res)
    got = [f["alpha"] for f in res["plateaus"]]
    assert len(got) == 3, f"expected 3 plateaus, got {len(got)}: {np.round(got, 3)}"
    for a, ref in zip(got, REF[name]["alpha"]):
        assert abs(a - ref) <= 0.1, f"alpha {a:.3f} vs reference {ref}"


@pytest.mark.parametrize("name", ["A", "B"])
def test_two_crossovers(data_file, name):
    res = result(data_file, name)
    got = [c["tau_c"] for c in res["crossovers"]]
    assert len(got) == 2, f"expected 2 crossovers, got {len(got)}: {np.round(got, 1)}"
    for t, ref in zip(got, REF[name]["tau_c"]):
        assert ref / 1.5 <= t <= ref * 1.5, f"tau_C {t:.4g} vs reference {ref}"


def test_single_particle_uses_block_jackknife(data_file, capsys):
    res = msd_gen.run(data_file("A"), dt=DT, particles=slice(0, 1))
    msd_gen.print_report(res)
    out = capsys.readouterr().out
    assert "block jackknife" in res["method"]
    assert "block jackknife" in out
    T_block = (3000 // 10) * 10.0          # block length in time units
    assert res["tau"].max() <= T_block
    assert np.all(np.isfinite(res["msd"])) and np.all(np.isfinite(res["sigma"]))
