r"""
Regression tests for problems found in review (each test fails on the old code and passes on the fixed code).

Run from the CornField folder:
    python christian_fall2026\tests\test_regressions.py
"""
import os
import sys
import time
import tempfile
from pathlib import Path
import numpy as np

HERE = Path(__file__).resolve().parent
for _p in (HERE.parent, HERE.parent / "tools", HERE.parent / "experiments"):   # flat folder or organized folders
    sys.path.insert(0, str(_p))
import lidar_tools as lt
import tree_biomass as tb
import fake_tests as ft


def test_circle_coverage_counts_the_whole_circle():
    """A 10 x 10 m scan cannot cover a 20 m circle (old code said 100%)."""
    rng = np.random.default_rng(0)
    x = rng.uniform(0, 10, 20000) + 396000; y = rng.uniform(0, 10, 20000) + 4440000
    z = rng.normal(0, 0.02, 20000) + 200
    hag, grid = lt.ground_surface(x, y, z)
    spot = (396005.0, 4440005.0, True)
    r = lt.ground_numbers(hag, lt.circle(x, y, spot, 20), grid, spot, 20)
    assert r["circle_covered"] < 0.1, r["circle_covered"]
    r = lt.ground_numbers(hag, lt.circle(x, y, spot, 3), grid, spot, 3)
    assert r["circle_covered"] > 0.9, r["circle_covered"]


def test_lai_flat_empty_and_zero_width_do_not_crash():
    rng = np.random.default_rng(1)
    x = rng.uniform(0, 5, 5000); y = rng.uniform(0, 5, 5000)
    assert np.isnan(lt.lai_of_points(x, y, np.full(5000, 1.0))[0])              # flat
    assert np.isnan(lt.lai_of_points(np.full(500, 2.0), np.full(500, 2.0), rng.uniform(0, 1, 500))[0])  # no width
    assert np.isnan(lt.lai_of_points(x[:5], y[:5], rng.uniform(0, 1, 5))[0])    # too few points
    assert np.isnan(lt.lai_voxel(np.array([]), np.array([]), np.array([]), 0.01))


def test_failed_selftest_exits_nonzero():
    import io
    import contextlib
    real = lt.ground_surface
    lt.ground_surface = lambda x, y, z, *a, **k: (np.zeros(len(x)) + 5.0, None)   # break the ground finder on purpose
    try:
        with contextlib.redirect_stdout(io.StringIO()):    # its (expected) FAIL lines are hidden
            lt.main(["selftest"])
        raise AssertionError("selftest should have exited with code 1")
    except SystemExit as e:
        assert e.code == 1, e.code
    finally:
        lt.ground_surface = real


def test_pulse_based_ground_uses_last_returns():
    class L:
        return_number = np.array([1, 2, 1, 1, 2, 3])
        number_of_returns = np.array([2, 2, 1, 3, 3, 3])
    m = lt.last_returns(L())
    assert m.tolist() == [False, True, True, False, False, True]

    class NoReturns:
        return_number = np.zeros(4, int)
        number_of_returns = np.zeros(4, int)
    assert lt.last_returns(NoReturns()) is None


def test_partial_circle_is_detected_for_biomass():
    assert abs(tb.circle_in_box(0, 0, 10, (0, -100), (100, 100)) - 0.5) < 0.02      # half the circle outside
    assert tb.circle_in_box(0, 0, 10, (-100, -100), (100, 100)) > 0.999


def test_trunk_scoring_is_one_to_one():
    truth = [dict(x=0.0, y=0.0, dbh=30.0)]
    found = [dict(x_meters=0.05, y_meters=0.0, dbh_centimeters=30.0),
             dict(x_meters=-0.05, y_meters=0.0, dbh_centimeters=31.0)]   # two detections of the same tree
    tp, fp, _, _ = ft.score(found, truth)
    assert (tp, fp) == (1, 1), (tp, fp)


def test_fingerprint_changes_when_input_changes():
    with tempfile.TemporaryDirectory() as d:
        p = Path(d) / "a.las"
        p.write_bytes(b"12345")
        f1 = lt.file_fingerprint([p], {"k": 1})
        assert f1 != lt.file_fingerprint([p], {"k": 2})              # settings are part of it
        time.sleep(1.1); p.write_bytes(b"123456")
        assert f1 != lt.file_fingerprint([p], {"k": 1})              # a changed file is noticed


if __name__ == "__main__":
    tests = [v for k, v in sorted(globals().items()) if k.startswith("test_")]
    bad = 0
    for t in tests:
        try:
            t(); print(f"PASS  {t.__name__}")
        except Exception as e:
            bad += 1; print(f"FAIL  {t.__name__}: {type(e).__name__} {e}")
    print(f"\n{len(tests) - bad} passed, {bad} failed")
    sys.exit(1 if bad else 0)