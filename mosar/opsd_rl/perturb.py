# SPDX-License-Identifier: Apache-2.0
"""Object-layout randomization shared by training and evaluation (`pose7_perenv_train`).

RoboLab reads the layout rule from environment variables (robolab/core/environments/runtime.py
and opsd_rl/perenv_pose.py). Object position = A + B:
  A  a per-environment base offset of up to N cm, fixed by the seed (opsd_rl/perenv_pose.py);
  B  a fresh offset of up to N cm and a yaw of up to 0.5 rad at every reset (reset event).
"""

from __future__ import annotations

import re


def resolve(preset: str, task: str | None = None, seed: int = 7) -> dict[str, str]:
    """`pose<N>_perenv_train` (N in cm) -> environment variables; `none` -> {}."""
    preset = (preset or "none").strip()
    if preset in ("", "none"):
        return {}
    m = re.fullmatch(r"pose(\d+(?:\.\d+)?)_perenv_train", preset)
    if not m:
        raise ValueError(f"unknown layout preset {preset!r} (expected pose<N>_perenv_train or none)")
    xy = f"{float(m.group(1)) / 100.0:.3f}"
    return {
        "OPSD_PERENV_POSE": "1",
        "OPSD_PERENV_XY": xy,          # A
        "OPSD_RAND_POSE": "1",
        "OPSD_USE_POSE_EVENT": "1",
        "OPSD_POSE_XY": xy,            # B
        "OPSD_POSE_CENTER_XY": "0.000",
        "OPSD_POSE_SEED": str(seed),
        "OPSD_POSE_YAW": "0.5",
    }


def as_shell(env: dict[str, str]) -> str:
    return " ".join(f"{k}={v}" for k, v in sorted(env.items()))


if __name__ == "__main__":
    import sys
    print(as_shell(resolve(sys.argv[1], seed=int(sys.argv[2]) if len(sys.argv) > 2 else 7)))
