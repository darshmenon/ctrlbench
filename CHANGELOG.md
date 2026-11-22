# Changelog

## Unreleased
- `ctrlbench/bench_fast_py.py`: can Python close the IK gap without C++? A numba-compiled solver and a batched numpy solver on the same UR3 DH damped least squares, checked against the numpy reference (identical iteration counts) before timing. On one pinned core: numpy about 1.75 ms, batched numpy about 0.57 ms per target (throughput only), numba about 54 us, C++ about 5 us. Run with `python -m ctrlbench.bench_fast_py out.json`; needs `numba`.
- Tests: unit tests for `rot_err`, the DH Jacobian (against finite differences), `dls_step`, `stats`, `time_calls` and the report loader/aggregator; none need MuJoCo or a C++ build.

## 0.1.0
- Measured C++ vs Python comparison of arm-control building blocks on a UR3: damped least squares IK (DH model with numpy and Eigen, MuJoCo model through the Python and C APIs), the Cartesian impedance law (numpy and Eigen, and the full Pinocchio path in both languages), and a 500 Hz ROS 2 round trip (rclpy and rclcpp).
- Every implementation pair is checked to produce the same results (same IK iteration counts, torque checksums within 1e-14) before timing.
- Runs are repeated, pinned to the least busy core, interleaved, and report median, p95, p99, jitter and the spread between repeats.
- `make build`, `make test`, `make bench`.
