"""Pure-NumPy tests of the Step 0 math (run with any Python: pytest tests/test_sse.py)."""
import importlib.util
import pathlib

import numpy as np

_p = pathlib.Path(__file__).resolve().parents[1] / "addon" / "sse.py"
_spec = importlib.util.spec_from_file_location("sse", _p)
sse = importlib.util.module_from_spec(_spec)
_spec.loader.exec_module(sse)


def test_architecture_examples():
    # §4.2: 20 m, PPM = 50 px/m  (F=50mm, Ws=36mm, Rx=... chosen to give 50 px/m at 20 m)
    ppm = sse.ppm_perspective(50.0, 36.0, 720.0, 20.0)
    assert abs(ppm - 50.0) < 1e-9
    assert abs(sse.displacement_px(ppm, 0.01) - 0.5) < 1e-9     # gravel: 0.5 px
    assert abs(sse.displacement_px(ppm, 0.12) - 6.0) < 1e-9     # stone wall: 6 px


def test_fade_distance_inverts_ppm():
    d = sse.fade_distance(50.0, 1920.0, 0.12, 36.0, 3.0)
    ppm = sse.ppm_perspective(50.0, 36.0, 1920.0, d)
    assert abs(sse.displacement_px(ppm, 0.12) - 3.0) < 1e-9
    assert sse.fade_distance(50, 1920, 0.12, 36, 1.0) > d       # fade_end is farther than fade_start


def test_epsilon_formula_and_zero_ppm():
    eps = sse.target_epsilon(0.5, np.array([100.0, 0.0]))
    assert abs(eps[0] - 0.005) < 1e-7 and eps[1] == np.float32(sse.HUGE_EPS_M)


def test_grazing_weight():
    n = np.array([[0.0, 0.0, 1.0], [0.0, 0.0, 1.0]])
    v = np.array([[0.0, 0.0, 1.0], [1.0, 0.0, 0.0]])
    w = sse.grazing_weight(n, v, 2.0)
    assert np.allclose(w, [1.0, 3.0])


def test_default_tier_table_matches_architecture():
    thr, eps = sse.tier_table(4)
    assert thr == [12.0, 4.0, 1.5] and eps == [0.5, 1.5, 4.0]
    assert [sse.tier_from_dpx(x, thr) for x in (20, 12, 5, 4, 2, 1.5, 1.0)] == [0, 0, 1, 1, 2, 2, 3]
    thr6, eps6 = sse.tier_table(6)
    assert len(thr6) == 5 and thr6[0] == 12.0 and abs(thr6[-1] - 1.5) < 1e-9


def test_hysteresis_prevents_flicker():
    thr = [12.0, 4.0, 1.5]
    series = [13, 11.5, 12.5, 11.0, 10.0, 13.9, 13.0]
    raw = [sse.tier_from_dpx(x, thr) for x in series]
    hyst = sse.tiers_with_hysteresis(series, thr, 0.15)
    changes = lambda s: sum(a != b for a, b in zip(s, s[1:]))
    assert changes(hyst) < changes(raw)
    assert hyst[0] == 0 and hyst[1] == 0
    # clamp (force_min_detail)
    assert max(sse.tiers_with_hysteresis([0.1, 0.2], thr, 0.15, max_lod_index=1)) == 1


def test_constant_runs_and_nearest():
    assert sse.constant_runs([1, 2, 3, 4], [5, 5, 7, 7]) == [(1, 5), (3, 7)]
    assert sse.nearest_present(2, [0, 3]) == 3
    assert sse.nearest_present(1, [0, 3]) == 0
