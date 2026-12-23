import os
import subprocess

import numpy as np
import pytest

from ctrlbench import bench_py as B
from ctrlbench import common as C

BUILD = os.environ.get("CTRLBENCH_BUILD", "build")
needs_model = pytest.mark.skipif(not os.path.isfile(C.UR3_XML), reason="UR3 MJCF not found, set CTRLBENCH_UR3_XML")
needs_build = pytest.mark.skipif(not os.path.isfile(f"{BUILD}/ik_dh"), reason="C++ not built (make build)")
needs_imp = pytest.mark.skipif(not os.path.isfile(f"{BUILD}/imp"), reason="imp not built (needs Pinocchio)")


def test_stats_percentiles_and_jitter():
    s = C.stats(np.arange(1, 101))
    assert s["n"] == 100 and s["median"] == pytest.approx(50.5)
    assert s["p95"] == pytest.approx(95.05) and s["p99"] == pytest.approx(99.01)
    assert s["jitter"] == pytest.approx(s["p99"] - s["median"])


def test_dh_fk_home_pose_is_a_rotation():
    R, p = C.fk(C.Q_HOME)
    assert np.allclose(R @ R.T, np.eye(3), atol=1e-12) and np.linalg.det(R) == pytest.approx(1.0)
    assert np.linalg.norm(p) < 0.6          # inside the UR3's reach


def test_ik_targets_are_reproducible():
    assert np.array_equal(C.make_ik_targets(10, seed=3), C.make_ik_targets(10, seed=3))
    assert not np.array_equal(C.make_ik_targets(10, seed=3), C.make_ik_targets(10, seed=4))


def test_numpy_ik_reaches_the_target_pose():
    t = C.make_ik_targets(15)
    for row in t:
        pt, Rt = row[:3], row[3:12].reshape(3, 3)
        q, it = B.solve_dh(C.Q_HOME, pt, Rt)
        R, p = C.fk(q)
        if it < C.IK_MAX_ITER:
            assert np.linalg.norm(p - pt) < 1e-3 and np.linalg.norm(C.rot_err(R, Rt)) < 1e-3


@needs_model
def test_mujoco_and_dh_ik_agree_on_iteration_counts():
    t = C.make_mj_targets(10)
    r = B.run_ik_mj(t)
    d = B.run_ik_dh(C.make_ik_targets(10))
    assert np.array_equal(r[:, 1], d[:, 1])          # same kinematics, same solver, same path


@needs_model
def test_pinocchio_path_matches_the_precomputed_law():
    pytest.importorskip("pinocchio", reason="Python Pinocchio not installed")
    s = C.make_states(25)
    a, b = B.run_imp_law(s), B.run_imp_pin(s)
    assert np.allclose(a[:, 2], b[:, 2], atol=1e-8)


@needs_model
@needs_build
def test_cpp_ik_matches_python(tmp_path):
    t = C.make_ik_targets(20)
    inp, out = tmp_path / "t.csv", tmp_path / "o.csv"
    C.write_csv(inp, t)
    subprocess.run([f"{BUILD}/ik_dh", str(inp), str(out)], check=True)
    c = np.loadtxt(out, delimiter=",", skiprows=1)
    p = B.run_ik_dh(t)
    assert np.array_equal(c[:, 1], p[:, 1]) and np.allclose(c[:, 2], p[:, 2], atol=1e-9)


@needs_model
@needs_imp
def test_cpp_impedance_matches_python(tmp_path):
    pytest.importorskip("pinocchio", reason="Python Pinocchio not installed")
    s = C.make_states(20)
    inp = tmp_path / "s.csv"
    C.write_csv(inp, s)
    for mode, fn in (("law", B.run_imp_law), ("pin", B.run_imp_pin)):
        out = tmp_path / f"{mode}.csv"
        subprocess.run([f"{BUILD}/imp", mode, C.UR3_XML, str(inp), str(out)], check=True)
        c = np.loadtxt(out, delimiter=",", skiprows=1)
        assert np.allclose(c[:, 2], fn(s)[:, 2], atol=1e-8)


# ---------- pure unit tests (no MuJoCo, no C++ build) ----------
def test_rot_err_is_zero_for_equal_rotations_and_antisymmetric():
    R = np.eye(3)
    assert np.allclose(C.rot_err(R, R), 0)
    c, s = np.cos(0.1), np.sin(0.1)
    Rz = np.array([[c, -s, 0], [s, c, 0], [0, 0, 1]])
    e = C.rot_err(R, Rz)
    assert np.allclose(e, -C.rot_err(Rz, R))
    assert e[2] == pytest.approx(np.sin(0.1))   # a small yaw shows up on z only
    assert np.allclose(e[:2], 0)


def test_jacobian_matches_finite_difference_of_fk():
    q = np.array([0.3, -1.1, 0.8, -0.4, 0.6, 0.2])
    J = C.jac_dh(C.fk_frames(q))
    assert J.shape == (6, 6)
    eps = 1e-6
    for i in range(6):
        dq = np.zeros(6)
        dq[i] = eps
        num = (C.fk(q + dq)[1] - C.fk(q - dq)[1]) / (2 * eps)
        assert np.allclose(J[:3, i], num, atol=1e-5)


def test_dls_step_is_damped_least_squares():
    J = np.diag([1.0, 2.0, 3.0, 4.0, 5.0, 6.0])
    e = np.ones(6)
    dq = C.dls_step(J, e)
    assert np.allclose(dq, [j / (j * j + C.IK_LAMBDA ** 2) for j in np.diag(J)])
    assert np.linalg.norm(C.dls_step(np.zeros((6, 6)), e)) == pytest.approx(0)   # singular: no blow-up


def test_stats_on_a_constant_series_has_no_spread():
    s = C.stats([5.0] * 10)
    assert s["median"] == s["p99"] == s["max"] == 5.0
    assert s["jitter"] == 0 and s["iqr"] == 0 and s["std"] == 0 and s["n"] == 10


def test_time_calls_runs_warmup_and_records_iterations():
    calls = []

    def fn(r):
        calls.append(r)
        return 7, 1.5
    out = B.time_calls([1, 2, 3], fn)
    assert len(calls) == 6                    # one untimed warm-up pass, then the timed pass
    assert out.shape == (3, 3)
    assert (out[:, 0] >= 0).all() and (out[:, 1] == 7).all() and (out[:, 2] == 1.5).all()


def test_report_load_aggregate_and_fmt(tmp_path):
    from ctrlbench import report as R
    (tmp_path / "raw").mkdir()
    hdr = "bench,impl,median,p95,p99,jitter,iqr,cpu_pct,rss_mb,achieved_rate,received,published\n"
    rows = "".join(f"ik_dh,{impl},{m},{m + 1},{m + 2},1,1,,,,,\n" for impl, ms in (("py", (100, 110)), ("cpp", (10, 12))) for m in ms)
    (tmp_path / "summary.csv").write_text(hdr + rows)
    for impl in ("py", "cpp"):   # raw columns: time_ns, iterations, checksum
        np.savetxt(tmp_path / "raw" / f"ik_dh_{impl}_0.csv", [[1000, 9, 0], [2000, 9, 0]], delimiter=",", header="t,it,chk")
    loaded = R.load(str(tmp_path))
    assert loaded[0]["median"] == 100.0 and np.isnan(loaded[0]["cpu_pct"])
    agg = {(a["bench"], a["impl"]): a for a in R.aggregate(loaded, str(tmp_path))}
    assert agg[("ik_dh", "py")]["median_us"] == 105.0
    assert agg[("ik_dh", "cpp")]["repeats"] == 2
    assert agg[("ik_dh", "py")]["per_iter_us"] == pytest.approx(0.15)   # median of 1000/1e3/10 and 2000/1e3/10
    assert R.fmt(1234.5) == "1,234"   # one more than 100 loses the decimals
    assert R.fmt(3.14159) == "3.14"


def test_report_table_survives_a_zero_cpp_median(tmp_path):
    from ctrlbench import report as R
    def row(impl, m):
        return dict(bench="imp_law", impl=impl, median=m, p95=m, p99=m, jitter=0.0, iqr=0.0)
    agg = R.aggregate([row("py", 1.0), row("cpp", 0.0)], str(tmp_path))
    assert "n/a" in R.table(agg, {})
    assert R.ratio(3.0, 1.5) == "2.0x"


def test_per_iter_us_with_a_single_raw_row(tmp_path):
    from ctrlbench import report as R
    (tmp_path / "raw").mkdir()
    (tmp_path / "raw" / "ik_dh_py_0.csv").write_text("t,it,chk\n1000,9,0\n")
    assert R.per_iter_us(str(tmp_path), "ik_dh", "py") == pytest.approx(0.1)


def test_quiet_problems_flags_governor_load_and_no_isolation():
    from ctrlbench.common import quiet_problems
    noisy = dict(governor="powersave", loadavg_at_start=[8.6, 9, 8], logical_cpus=22, isolcpus=False)
    assert len(quiet_problems(noisy)) == 3
    ok = dict(governor="performance", loadavg_at_start=[0.2, 0.2, 0.2], logical_cpus=22, isolcpus=True)
    assert quiet_problems(ok) == []
