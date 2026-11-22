"""Can Python close the IK gap without C++? numba-compiled solver and a batched numpy solver, same
UR3 DH damped least squares, same targets, same settings as bench_py.run_ik_dh.

Usage: taskset -c N python -m ctrlbench.bench_fast_py out.json [repeats]
"""
import json
import sys
import time

import numpy as np
from numba import njit

from ctrlbench import common as C
from ctrlbench.bench_py import solve_dh

perf = time.perf_counter_ns
A, D, AL = C.DH_A, C.DH_D, C.DH_ALPHA
LAM2, TOL, MAXIT = C.IK_LAMBDA ** 2, C.IK_TOL, C.IK_MAX_ITER


@njit(cache=False, fastmath=False)
def _solve_nb(q0, pt, Rt, A, D, AL, lam2, tol, maxit):
    q = q0.copy()
    T = np.empty((7, 4, 4))
    J = np.empty((6, 6))
    e = np.empty(6)
    for it in range(maxit):
        T[0] = np.eye(4)
        for i in range(6):
            ct, st, ca, sa = np.cos(q[i]), np.sin(q[i]), np.cos(AL[i]), np.sin(AL[i])
            M = np.array([[ct, -st * ca, st * sa, A[i] * ct],
                          [st, ct * ca, -ct * sa, A[i] * st],
                          [0.0, sa, ca, D[i]],
                          [0.0, 0.0, 0.0, 1.0]])
            T[i + 1] = T[i] @ M
        Rc = T[6, :3, :3]
        e[:3] = pt - T[6, :3, 3]
        e[3:] = 0.0
        for k in range(3):
            c = np.cross(Rc[:, k], Rt[:, k])
            e[3] += 0.5 * c[0]
            e[4] += 0.5 * c[1]
            e[5] += 0.5 * c[2]
        n = np.sqrt((e * e).sum())
        if n < tol:
            return q, it
        pe = T[6, :3, 3]
        for i in range(6):
            z = T[i, :3, 2].copy()
            p = T[i, :3, 3].copy()
            J[:3, i] = np.cross(z, pe - p)
            J[3:, i] = z
        Mx = J @ J.T + lam2 * np.eye(6)
        q = q + J.T @ np.linalg.solve(Mx, e)
    return q, maxit


def run_numba(targets):
    def one(row):
        q, it = _solve_nb(C.Q_HOME, row[:3].copy(), row[3:12].reshape(3, 3).copy(), A, D, AL, LAM2, TOL, MAXIT)
        return it, float(q.sum())
    return time_calls(targets, one)


def time_calls(rows, fn):
    for r in rows:
        fn(r)
    out = np.empty((len(rows), 3))
    for i, r in enumerate(rows):
        t0 = perf()
        it, chk = fn(r)
        out[i] = (perf() - t0, it, chk)
    return out


def _dh_b(th, d, a, al):
    n = th.shape[0]
    ct, st, ca, sa = np.cos(th), np.sin(th), np.cos(al), np.sin(al)
    M = np.zeros((n, 4, 4))
    M[:, 0, 0], M[:, 0, 1], M[:, 0, 2], M[:, 0, 3] = ct, -st * ca, st * sa, a * ct
    M[:, 1, 0], M[:, 1, 1], M[:, 1, 2], M[:, 1, 3] = st, ct * ca, -ct * sa, a * st
    M[:, 2, 1], M[:, 2, 2], M[:, 2, 3] = sa, ca, d
    M[:, 3, 3] = 1.0
    return M


def solve_batch(pt, Rt):
    """All targets at once; each row stops updating once converged so iteration counts match."""
    n = pt.shape[0]
    q = np.tile(C.Q_HOME, (n, 1))
    iters = np.full(n, MAXIT)
    active = np.ones(n, bool)
    eye6 = LAM2 * np.eye(6)
    for it in range(MAXIT + 1):
        T = [np.tile(np.eye(4), (n, 1, 1))]
        for i in range(6):
            T.append(T[-1] @ _dh_b(q[:, i], D[i], A[i], AL[i]))
        Rc = T[6][:, :3, :3]
        pe = T[6][:, :3, 3]
        rot = 0.5 * sum(np.cross(Rc[:, :, k], Rt[:, :, k]) for k in range(3))
        e = np.concatenate([pt - pe, rot], axis=1)
        done = active & (np.linalg.norm(e, axis=1) < TOL)
        iters[done] = it
        active &= ~done
        if not active.any() or it == MAXIT:
            break
        J = np.empty((n, 6, 6))
        for i in range(6):
            z, p = T[i][:, :3, 2], T[i][:, :3, 3]
            J[:, :3, i] = np.cross(z, pe - p)
            J[:, 3:, i] = z
        Mx = J @ J.transpose(0, 2, 1) + eye6
        dq = (J.transpose(0, 2, 1) @ np.linalg.solve(Mx, e[:, :, None]))[:, :, 0]
        q[active] += dq[active]
    return q, iters


def main(argv):
    out_path = argv[1]
    reps = int(argv[2]) if len(argv) > 2 else 5
    targets = C.make_ik_targets(500, 0)
    pt, Rt = targets[:, :3].copy(), targets[:, 3:12].reshape(-1, 3, 3).copy()

    # correctness first: same iteration counts and joint sums as the numpy reference
    ref = [solve_dh(C.Q_HOME, r[:3], r[3:12].reshape(3, 3)) for r in targets]
    ref_it = np.array([r[1] for r in ref])
    ref_sum = np.array([r[0].sum() for r in ref])
    nb = run_numba(targets)
    qb, itb = solve_batch(pt, Rt)
    check = dict(
        numba_iters_equal=bool((nb[:, 1] == ref_it).all()),
        numba_max_sum_diff=float(np.abs(nb[:, 2] - ref_sum).max()),
        batch_iters_equal=bool((itb == ref_it).all()),
        batch_max_sum_diff=float(np.abs(qb.sum(1) - ref_sum).max()),
        total_iters=int(ref_it.sum()),
    )
    print(check, flush=True)

    res = dict(check=check, repeats=[])
    for r in range(reps):
        py = np.empty(len(targets))
        for i, row in enumerate(targets):          # numpy per-call (the existing benchmark)
            t0 = perf()
            solve_dh(C.Q_HOME, row[:3], row[3:12].reshape(3, 3))
            py[i] = perf() - t0
        nbt = run_numba(targets)[:, 0]
        bt = []
        for _ in range(5):
            t0 = perf()
            solve_batch(pt, Rt)
            bt.append(perf() - t0)
        res["repeats"].append(dict(
            numpy=C.stats(py / 1e3), numba=C.stats(nbt / 1e3),
            batch_total_us=float(np.median(bt) / 1e3), batch_per_target_us=float(np.median(bt) / 1e3 / len(targets))))
        print(r, res["repeats"][-1]["numpy"]["median"], res["repeats"][-1]["numba"]["median"],
              res["repeats"][-1]["batch_per_target_us"], flush=True)
    C.save_json(out_path, res)


if __name__ == "__main__":
    main(sys.argv)
