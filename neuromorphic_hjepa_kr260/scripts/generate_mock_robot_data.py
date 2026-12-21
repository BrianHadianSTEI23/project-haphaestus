#!/usr/bin/env python3
"""
Deterministic Mock Robot Trajectory & Procedural RGB Scene Generator (Section 18).
Mecanum 4-wheel mobile robot at dt = 20 ms (50 Hz).
Generates Scenarios A through F:
  - Scenario A: Straight-line motion  (vx=0.5, vy=0.0, w=0.0)
  - Scenario B: Lateral motion        (vx=0.0, vy=0.3, w=0.0)
  - Scenario C: Rotation              (vx=0.0, vy=0.0, w=0.5)
  - Scenario D: Diagonal movement     (vx=0.3, vy=0.3, w=0.2)
  - Scenario E: Disturbance/slippage  (vx_actual = vx_cmd * (1 - delta(t)), noisy IMU/wheels)
  - Scenario F: Action transition     (stepped command changes at predefined indices)

NOTE: Synthetic hardware verification inputs only. They do NOT establish that a
      random-weight model has learned a physically accurate world model.
"""

from __future__ import annotations
import json
import math
import sys
from pathlib import Path
import numpy as np

ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT))

from reference.fixed_point import float_to_q4_12

SEED = 42
DT = 0.02            # 20 ms robot control step
NUM_STEPS = 12       # Steps per scenario
IMG_H = 32
IMG_W = 32
IMG_C = 3

# Mecanum geometry parameters (meters)
WHEEL_RADIUS = 0.05
LX_PLUS_LY = 0.25


def mecanum_ik(vx: float, vy: float, omega: float) -> list[float]:
    """Compute 4-wheel angular velocities (rad/s) for a Mecanum mobile robot."""
    w1 = (vx - vy - LX_PLUS_LY * omega) / WHEEL_RADIUS
    w2 = (vx + vy + LX_PLUS_LY * omega) / WHEEL_RADIUS
    w3 = (vx + vy - LX_PLUS_LY * omega) / WHEEL_RADIUS
    w4 = (vx - vy + LX_PLUS_LY * omega) / WHEEL_RADIUS
    # Normalize to [-4, +4] range cleanly representable in Q4.12
    return [w / 10.0 for w in (w1, w2, w3, w4)]


def render_procedural_rgb(x: float, y: float, theta: float, step_idx: int) -> np.ndarray:
    """
    Deterministic procedural 32x32x3 uint8 RGB scene with background gradient,
    floor grid lines, and a moving high-contrast landmark box.
    """
    img = np.zeros((IMG_H, IMG_W, IMG_C), dtype=np.uint8)
    # Sky/floor background gradient shifting with heading theta
    shift_x = int(round(theta * 12.0 + y * 10.0))
    shift_y = int(round(x * 8.0))
    for r in range(IMG_H):
        for c in range(IMG_W):
            if r < IMG_H // 2:
                # Upper background with deterministic horizon pattern
                img[r, c, 0] = (30 + ((c + shift_x) & 31) * 3) & 0xFF
                img[r, c, 1] = (45 + r * 4) & 0xFF
                img[r, c, 2] = (90 + ((c - shift_x) & 15) * 6) & 0xFF
            else:
                # Textured floor grid
                grid = 180 if (((r + shift_y) % 6 == 0) or ((c + shift_x) % 6 == 0)) else 60
                img[r, c, 0] = grid
                img[r, c, 1] = (grid // 2 + 40) & 0xFF
                img[r, c, 2] = 50

    # Moving foreground object whose screen position tracks robot pose
    obj_cx = int(16 + round(8.0 * math.sin(theta + 0.3 * step_idx) - y * 10.0)) % IMG_W
    obj_cy = max(6, min(IMG_H - 7, int(18 - round(x * 4.0))))
    for dr in range(-3, 4):
        for dc in range(-3, 4):
            rr = max(0, min(IMG_H - 1, obj_cy + dr))
            cc = max(0, min(IMG_W - 1, obj_cx + dc))
            img[rr, cc, 0] = 235
            img[rr, cc, 1] = 80
            img[rr, cc, 2] = 40
    return img


def generate_scenario(name: str, rng: np.random.Generator, cmd_fn, slip_fn, noise_std: float = 0.0) -> dict:
    x, y, theta = 0.0, 0.0, 0.0
    prev_vx, prev_vy, prev_w = 0.0, 0.0, 0.0
    steps = []
    images = []

    for k in range(NUM_STEPS):
        t_sec = round(k * DT, 4)
        vx_cmd, vy_cmd, w_cmd = cmd_fn(k)
        delta = slip_fn(k)

        vx_act = vx_cmd * (1.0 - delta)
        vy_act = vy_cmd * (1.0 - 0.5 * delta)
        w_act = w_cmd

        # Accelerations (capped gently for Q4.12 headroom)
        ax = (vx_act - prev_vx) / DT
        ay = (vy_act - prev_vy) / DT
        az = 0.981  # gravity scaled by 0.1g for Q4.12 dynamic range
        wx = float(rng.normal(0.0, noise_std)) if noise_std > 0 else 0.0
        wy = float(rng.normal(0.0, noise_std)) if noise_std > 0 else 0.0
        wz = w_act + (float(rng.normal(0.0, noise_std)) if noise_std > 0 else 0.0)

        wheels = mecanum_ik(vx_act, vy_act, w_act)
        if noise_std > 0:
            ax += float(rng.normal(0.0, noise_std))
            ay += float(rng.normal(0.0, noise_std))
            wheels = [w + float(rng.normal(0.0, noise_std)) for w in wheels]

        # Integrate pose
        x += (vx_act * math.cos(theta) - vy_act * math.sin(theta)) * DT
        y += (vx_act * math.sin(theta) + vy_act * math.cos(theta)) * DT
        theta += w_act * DT

        img = render_procedural_rgb(x, y, theta, k)
        images.append(img)

        # 13-dim proprioception: [vx, vy, w, ax, ay, az, wx, wy, wz, v1, v2, v3, v4]
        # Scale acceleration by 0.1 so step transitions stay cleanly in Q4.12 [-8, +8)
        proprio_f = [
            vx_act, vy_act, w_act,
            ax * 0.1, ay * 0.1, az,
            wx, wy, wz,
            wheels[0], wheels[1], wheels[2], wheels[3],
        ]
        action_f = [vx_cmd, vy_cmd, w_cmd]

        steps.append({
            "step": k,
            "timestamp_s": t_sec,
            "cmd_vel": [vx_cmd, vy_cmd, w_cmd],
            "actual_vel": [vx_act, vy_act, w_act],
            "disturbance_delta": delta,
            "imu": [ax, ay, az, wx, wy, wz],
            "wheel_vel": wheels,
            "pose": [round(x, 5), round(y, 5), round(theta, 5)],
            "proprio_float": [round(v, 6) for v in proprio_f],
            "proprio_q4_12": [float_to_q4_12(v) for v in proprio_f],
            "action_float": [round(v, 6) for v in action_f],
            "action_q4_12": [float_to_q4_12(v) for v in action_f],
        })
        prev_vx, prev_vy, prev_w = vx_act, vy_act, w_act

    goal_state = {
        "target_pose": [round(x + 0.5, 4), round(y, 4), round(theta, 4)],
        "description": f"Synthetic goal state for {name}",
    }
    return {
        "scenario": name,
        "dt_s": DT,
        "num_steps": NUM_STEPS,
        "image_shape": [IMG_H, IMG_W, IMG_C],
        "goal_state": goal_state,
        "steps": steps,
    }, np.stack(images, axis=0)


def generate_all() -> None:
    rng = np.random.default_rng(SEED)
    out_dir = ROOT / "datasets" / "mock_robot_data"
    out_dir.mkdir(parents=True, exist_ok=True)

    scenario_specs = [
        ("scenario_A_straight",   lambda k: (0.5, 0.0, 0.0), lambda k: 0.0, 0.0),
        ("scenario_B_lateral",    lambda k: (0.0, 0.3, 0.0), lambda k: 0.0, 0.0),
        ("scenario_C_rotation",   lambda k: (0.0, 0.0, 0.5), lambda k: 0.0, 0.0),
        ("scenario_D_diagonal",   lambda k: (0.3, 0.3, 0.2), lambda k: 0.0, 0.0),
        (
            "scenario_E_disturbance",
            lambda k: (0.5, 0.1, 0.0),
            lambda k: 0.15 + 0.25 * math.sin(0.6 * k) if k >= 3 else 0.0,
            0.03,
        ),
        (
            "scenario_F_transition",
            lambda k: (0.5, 0.0, 0.0) if k < 4 else ((0.0, 0.4, 0.0) if k < 8 else (0.2, -0.2, 0.5)),
            lambda k: 0.0,
            0.0,
        ),
    ]

    index = {"seed": SEED, "dt_s": DT, "scenarios": []}
    for name, cmd_fn, slip_fn, noise in scenario_specs:
        meta, imgs = generate_scenario(name, rng, cmd_fn, slip_fn, noise_std=noise)
        (out_dir / f"{name}.json").write_text(json.dumps(meta, indent=2) + "\n", encoding="utf-8")
        np.save(out_dir / f"{name}_images.npy", imgs)
        index["scenarios"].append({
            "name": name,
            "metadata_path": f"datasets/mock_robot_data/{name}.json",
            "images_path": f"datasets/mock_robot_data/{name}_images.npy",
            "num_steps": NUM_STEPS,
        })

    (out_dir / "dataset_index.json").write_text(json.dumps(index, indent=2) + "\n", encoding="utf-8")
    print(f"[generate_mock_robot_data] Generated {len(scenario_specs)} deterministic Mecanum scenarios in {out_dir}")


if __name__ == "__main__":
    generate_all()
