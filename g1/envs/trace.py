"""The run's tick-by-tick record: ``trace.npz``.

Every ``g1 run`` writes each control tick to ``trace.npz`` in its run directory:
what was commanded (q, the arm_sdk weight, kp, kd, the base velocity) and what
LowState measured (q, dq, tau_est, the IMU), plus, on the twin, its true base pose
(in-process: each tick; --sim: from the twin's Summary, ``fill_base_true``). Comparing two
runs (the twin's and the robot's) is ``g1t trace`` in bwscampus/rl-training (g1-training/).
"""
from __future__ import annotations

from pathlib import Path

import numpy as np

from g1.core.config import NUM_JOINTS


class Trace:
    FIELDS = ("t", "q_cmd", "weight", "kp", "kd", "base_cmd", "q", "dq", "tau", "quat", "base_true")

    def __init__(self, path: Path, env_name: str) -> None:
        self.path = Path(path)
        self.env = env_name
        self.rows: dict[str, list] = {k: [] for k in self.FIELDS}

    def add(self, t: float, action, q, dq, tau, quat, base_true) -> None:
        cmd = np.full(NUM_JOINTS, np.nan)
        cmd[list(action.joints)] = np.asarray(action.q)[list(action.joints)]
        r = self.rows
        r["t"].append(t)
        r["q_cmd"].append(cmd)
        r["weight"].append(float(action.weight))
        r["kp"].append(float(action.kp))
        r["kd"].append(float(action.kd))
        r["base_cmd"].append(np.asarray(action.base if action.base is not None else (0.0, 0.0, 0.0), dtype=float))
        nan = np.full(NUM_JOINTS, np.nan)
        r["q"].append(np.asarray(q, dtype=float))
        r["dq"].append(nan if dq is None else np.asarray(dq, dtype=float))
        r["tau"].append(nan if tau is None else np.asarray(tau, dtype=float))
        r["quat"].append(np.full(4, np.nan) if quat is None else np.asarray(quat, dtype=float))
        r["base_true"].append(np.full(3, np.nan) if base_true is None else np.asarray(base_true, dtype=float))

    def save(self) -> Path:
        self.path.parent.mkdir(parents=True, exist_ok=True)
        np.savez_compressed(self.path, env=self.env, **{k: np.asarray(v) for k, v in self.rows.items()})
        print(f"trace: {len(self.rows['t'])} ticks -> {self.path}")
        return self.path


def fill_base_true(path: Path, truth: list) -> None:
    """A --sim run's trace: the twin's true base pose ([monotonic s, x, y, yaw] rows, from its
    Summary) interpolated onto the ticks, which the host stamps on the same clock. Ticks outside
    the twin's samples stay NaN."""
    tr = load(path)
    rows = np.asarray(truth, dtype=float)
    if rows.ndim != 2 or rows.shape[1] != 4 or len(rows) < 2 or np.isfinite(tr["base_true"]).any():
        return
    t = tr["t"]
    yaw = np.unwrap(rows[:, 3])
    base = np.stack([np.interp(t, rows[:, 0], rows[:, 1]), np.interp(t, rows[:, 0], rows[:, 2]),
                     np.remainder(np.interp(t, rows[:, 0], yaw) + np.pi, 2 * np.pi) - np.pi], axis=1)
    base[(t < rows[0, 0]) | (t > rows[-1, 0])] = np.nan
    tr["base_true"] = base
    np.savez_compressed(path, **tr)


def load(path) -> dict:
    """A trace.npz, or a run directory holding one."""
    path = Path(path)
    if path.is_dir():
        path = path / "trace.npz"
    with np.load(path, allow_pickle=False) as z:
        return {k: z[k] for k in z.files}
