"""
MuJoCo 6.0m x 4.0m Asymmetric P-Loop JetAuto Corridor Environment
Faithfully reproduces Section 6 of HJEPA_JetAuto_Thesis_Draft_and_Defense_Strategy_Highlighted.pdf:
  - Matched Asymmetric P-Loop: 5.6m central shortcut vs. 9.3m outer detour (1.1-1.3m aisle width)
  - 5 Standardized Benchmark Tasks (T1-T5):
      T1: Blind-Corner Stitching (unseen Zone A -> Zone C, open/outer routes)
      T2: Blocked-Shortcut Rerouting (central shortcut barrier closed unseen)
      T3: Moving Distractor D crossing open Junction B at ~0.6 m/s
      T4: Lighting / Appearance Shift (dimmed overhead lights + swapped poster hues)
      T5: Payload Yaw-Drift Residual Check (off-center 1 kg mass yaw bias)
  - Radial 2D LiDAR e-stop check (d_min < 0.25 m) + exact grid geodesic distance oracle (SPL, Spearman rho)
"""

from __future__ import annotations
import collections
import math
import os
from pathlib import Path
import numpy as np
import mujoco

os.environ.setdefault("MUJOCO_GL", "egl")

XML_PATH = Path(__file__).resolve().parent / "jetauto_ploop.xml"

ZONE_A_START = np.array([-2.35, -1.42, 0.0], dtype=np.float32)
ZONE_C_GOAL  = np.array([ 0.55,  1.42], dtype=np.float32)

# Static obstacle boxes (cx, cy, hx, hy) matching jetauto_ploop.xml
STATIC_BOXES = [
    (-1.975,  0.575, 1.025, 1.425),  # inner_west_block
    ( 0.975,  0.000, 0.825, 0.850),  # inner_mid_block
]
BARRIER_BOX = (-0.40, -0.20, 0.54, 0.08)


def point_to_box_dist(x: float, y: float, cx: float, cy: float, hx: float, hy: float) -> float:
    dx = max(abs(x - cx) - hx, 0.0)
    dy = max(abs(y - cy) - hy, 0.0)
    return math.hypot(dx, dy)


def min_lidar_clearance(x: float, y: float, barrier_closed: bool, distractor_xy: tuple[float, float] | None) -> float:
    """Exact radial 2D LiDAR clearance from robot center (meters) to walls/barrier/distractor."""
    d_wall = min(3.0 - x, x - (-3.0), 2.0 - y, y - (-2.0))
    d_min = d_wall
    for bx, by, hx, hy in STATIC_BOXES:
        d_min = min(d_min, point_to_box_dist(x, y, bx, by, hx, hy))
    if barrier_closed:
        d_min = min(d_min, point_to_box_dist(x, y, *BARRIER_BOX))
    if distractor_xy is not None:
        d_min = min(d_min, max(0.0, math.hypot(x - distractor_xy[0], y - distractor_xy[1]) - 0.16))
    return float(d_min)


class GeodesicGridOracle:
    """Computes exact wall-aware geodesic distance field to Zone C Goal (for SPL and Spearman rho)."""

    def __init__(self, barrier_closed: bool = False, res: float = 0.10):
        self.res = res
        self.nx = int(round(6.0 / res))
        self.ny = int(round(4.0 / res))
        self.barrier_closed = barrier_closed
        self.dist = np.full((self.nx, self.ny), np.inf, dtype=np.float32)
        self._build(ZONE_C_GOAL[0], ZONE_C_GOAL[1])

    def _xy_to_ij(self, x: float, y: float) -> tuple[int, int]:
        i = int(np.clip(round((x + 3.0 - 0.5 * self.res) / self.res), 0, self.nx - 1))
        j = int(np.clip(round((y + 2.0 - 0.5 * self.res) / self.res), 0, self.ny - 1))
        return i, j

    def _ij_to_xy(self, i: int, j: int) -> tuple[float, float]:
        return -3.0 + (i + 0.5) * self.res, -2.0 + (j + 0.5) * self.res

    def _is_free(self, i: int, j: int) -> bool:
        x, y = self._ij_to_xy(i, j)
        return min_lidar_clearance(x, y, self.barrier_closed, None) >= 0.18

    def _build(self, gx: float, gy: float) -> None:
        gi, gj = self._xy_to_ij(gx, gy)
        self.dist[gi, gj] = 0.0
        q = collections.deque([(gi, gj)])
        nbrs = [(-1, 0, 1.0), (1, 0, 1.0), (0, -1, 1.0), (0, 1, 1.0),
                (-1, -1, 1.4142), (-1, 1, 1.4142), (1, -1, 1.4142), (1, 1, 1.4142)]
        while q:
            ci, cj = q.popleft()
            cd = self.dist[ci, cj]
            for di, dj, w in nbrs:
                ni, nj = ci + di, cj + dj
                if 0 <= ni < self.nx and 0 <= nj < self.ny and self._is_free(ni, nj):
                    nd = cd + w * self.res
                    if nd + 1e-5 < self.dist[ni, nj]:
                        self.dist[ni, nj] = nd
                        q.append((ni, nj))

    def query(self, x: float, y: float) -> float:
        i, j = self._xy_to_ij(x, y)
        d = float(self.dist[i, j])
        if math.isfinite(d):
            return d
        # Fallback to nearest finite neighbor
        best = 12.0
        for di in range(-2, 3):
            for dj in range(-2, 3):
                ni, nj = i + di, j + dj
                if 0 <= ni < self.nx and 0 <= nj < self.ny and math.isfinite(self.dist[ni, nj]):
                    best = min(best, float(self.dist[ni, nj]) + math.hypot(di, dj) * self.res)
        return best


class JetAutoPLoopEnv:
    """MuJoCo 6.0m x 4.0m Asymmetric P-Loop JetAuto Corridor Environment."""

    def __init__(self, obs_size: tuple[int, int] = (64, 64), frame_skip: int = 20):
        # dt = 0.01 * 20 = 0.20 s (5 Hz planner tick, matching Thesis Section 6.1)
        self.obs_size = obs_size
        self.frame_skip = frame_skip
        self.dt_step = 0.01 * frame_skip

        self.model = mujoco.MjModel.from_xml_path(str(XML_PATH))
        self.data = mujoco.MjData(self.model)

        self.fp_renderer = mujoco.Renderer(self.model, height=obs_size[0], width=obs_size[1])
        self.jx = mujoco.mj_name2id(self.model, mujoco.mjtObj.mjOBJ_JOINT, "slide_x")
        self.jy = mujoco.mj_name2id(self.model, mujoco.mjtObj.mjOBJ_JOINT, "slide_y")
        self.jz = mujoco.mj_name2id(self.model, mujoco.mjtObj.mjOBJ_JOINT, "hinge_z")
        self.barrier_body = mujoco.mj_name2id(self.model, mujoco.mjtObj.mjOBJ_BODY, "movable_barrier")
        self.distractor_body = mujoco.mj_name2id(self.model, mujoco.mjtObj.mjOBJ_BODY, "distractor_d")

        self.light_ids = [
            mujoco.mj_name2id(self.model, mujoco.mjtObj.mjOBJ_LIGHT, n)
            for n in ("overhead_1", "overhead_2", "ambient_fill")
        ]
        self.default_diffuse = self.model.light_diffuse.copy()

        self.poster_mat_ids = [
            mujoco.mj_name2id(self.model, mujoco.mjtObj.mjOBJ_MATERIAL, n)
            for n in ("poster_1", "poster_2", "poster_3")
        ]
        self.default_mat_rgba = self.model.mat_rgba.copy()

        # First-order motor lag (tau = 0.08 s) state
        self.cmd_filtered = np.zeros(3, dtype=np.float32)
        self.barrier_closed = False
        self.distractor_active = False
        self.yaw_drift = 0.0
        self.t_sim = 0.0
        self.rng = np.random.default_rng(42)

        self.oracle_open = GeodesicGridOracle(barrier_closed=False)
        self.oracle_closed = GeodesicGridOracle(barrier_closed=True)

    def _set_distractor_pos(self, t_sec: float) -> tuple[float, float] | None:
        if not self.distractor_active:
            self.model.body_pos[self.distractor_body] = [-0.40, 10.0, 0.28]
            return None
        # Oscillates across open Junction B at ~0.6 m/s without touching walls (x in [-0.75, 0.0], y = -1.10..-1.65)
        dy = -1.35 + 0.35 * math.sin(1.7 * t_sec)
        dx = -0.40 + 0.25 * math.cos(1.1 * t_sec)
        self.model.body_pos[self.distractor_body] = [dx, dy, 0.28]
        return (dx, dy)

    def configure_task(self, task: str, rng: np.random.Generator | None = None) -> None:
        r = self.rng if rng is None else rng
        # Restore defaults
        self.model.light_diffuse[:] = self.default_diffuse
        self.model.mat_rgba[:] = self.default_mat_rgba
        self.barrier_closed = False
        self.distractor_active = False
        self.yaw_drift = 0.0

        if task == "T2":
            self.barrier_closed = True
        elif task == "T3":
            self.distractor_active = True
        elif task == "T4":
            # Dimmed LEDs + swapped poster hues
            self.model.light_diffuse[self.light_ids] = self.default_diffuse[self.light_ids] * 0.45
            perm = [self.poster_mat_ids[2], self.poster_mat_ids[0], self.poster_mat_ids[1]]
            for dst, src in zip(self.poster_mat_ids, perm):
                self.model.mat_rgba[dst] = self.default_mat_rgba[src]
        elif task == "T5":
            # Off-center 1 kg payload yaw drift bias
            self.yaw_drift = 0.28
        elif task == "DR":
            # Domain randomization for training corpus
            scale = float(r.uniform(0.55, 1.15))
            self.model.light_diffuse[self.light_ids] = self.default_diffuse[self.light_ids] * scale
            self.barrier_closed = bool(r.random() < 0.35)
            self.distractor_active = bool(r.random() < 0.25)

        if self.barrier_closed:
            self.model.body_pos[self.barrier_body] = [-0.40, -0.20, 0.28]
        else:
            self.model.body_pos[self.barrier_body] = [-0.40, 10.0, 0.28]

    def reset(self, task: str = "T1", start_pose: np.ndarray | None = None, seed: int | None = None):
        if seed is not None:
            self.rng = np.random.default_rng(seed)
        mujoco.mj_resetData(self.model, self.data)
        self.configure_task(task, self.rng)
        self.t_sim = 0.0
        self.cmd_filtered[:] = 0.0

        if start_pose is None:
            sx = float(ZONE_A_START[0] + self.rng.uniform(-0.18, 0.18))
            sy = float(ZONE_A_START[1] + self.rng.uniform(-0.12, 0.12))
            st = float(self.rng.uniform(-0.15, 0.15))
        else:
            sx, sy, st = float(start_pose[0]), float(start_pose[1]), float(start_pose[2])

        # Relative to body initial pos (-2.35, -1.42)
        self.data.qpos[self.jx] = sx - float(ZONE_A_START[0])
        self.data.qpos[self.jy] = sy - float(ZONE_A_START[1])
        self.data.qpos[self.jz] = st
        self.data.qvel[:] = 0.0
        self._set_distractor_pos(0.0)
        mujoco.mj_forward(self.model, self.data)
        return self.render_fp(), self.get_info()

    def get_pose(self) -> np.ndarray:
        x = float(self.data.qpos[self.jx] + ZONE_A_START[0])
        y = float(self.data.qpos[self.jy] + ZONE_A_START[1])
        th = float(self.data.qpos[self.jz])
        return np.array([x, y, th], dtype=np.float32)

    def get_info(self) -> dict:
        pose = self.get_pose()
        d_xy = None
        if self.distractor_active:
            bp = self.model.body_pos[self.distractor_body]
            d_xy = (float(bp[0]), float(bp[1]))
        d_min = min_lidar_clearance(float(pose[0]), float(pose[1]), self.barrier_closed, d_xy)
        oracle = self.oracle_closed if self.barrier_closed else self.oracle_open
        geo = oracle.query(float(pose[0]), float(pose[1]))
        goal_dist = float(math.hypot(pose[0] - ZONE_C_GOAL[0], pose[1] - ZONE_C_GOAL[1]))
        return {
            "pose": pose,
            "d_min": d_min,
            "lidar_stop": d_min < 0.25,
            "geodesic": geo,
            "goal_dist": goal_dist,
            "reached": goal_dist <= 0.45,
            "barrier_closed": self.barrier_closed,
        }

    def step(self, action: np.ndarray):
        act = np.clip(np.asarray(action, dtype=np.float32), -1.0, 1.0)
        vx_t = float(act[0] * 0.60)
        vy_t = float(act[1] * 0.40)
        wz_t = float(act[2] * 1.40) + self.yaw_drift

        # First-order motor lag (tau ~ 0.08 s) + mild anisotropic slip noise
        alpha = self.dt_step / (0.08 + self.dt_step)
        target = np.array([vx_t, vy_t, wz_t], dtype=np.float32)
        self.cmd_filtered = (1.0 - alpha) * self.cmd_filtered + alpha * target
        slip = self.rng.normal(0.0, [0.015, 0.02, 0.02])
        vx_b, vy_b, wz_b = self.cmd_filtered + slip

        for _ in range(self.frame_skip):
            self.t_sim += 0.01
            self._set_distractor_pos(self.t_sim)
            th = float(self.data.qpos[self.jz])
            c, s = math.cos(th), math.sin(th)
            self.data.ctrl[0] = c * vx_b - s * vy_b
            self.data.ctrl[1] = s * vx_b + c * vy_b
            self.data.ctrl[2] = wz_b
            mujoco.mj_step(self.model, self.data)

        return self.render_fp(), self.get_info()

    def render_fp(self) -> np.ndarray:
        self.fp_renderer.update_scene(self.data, camera="front_cam")
        return self.fp_renderer.render().copy()

    def render_goal_image(self) -> np.ndarray:
        """Capture Zone C reference goal photo o_g (zero AprilTags)."""
        saved_qpos = self.data.qpos.copy()
        saved_qvel = self.data.qvel.copy()
        self.data.qpos[self.jx] = float(ZONE_C_GOAL[0] - ZONE_A_START[0])
        self.data.qpos[self.jy] = float(ZONE_C_GOAL[1] - ZONE_A_START[1])
        self.data.qpos[self.jz] = math.pi  # Facing West/North toward Zone C station
        self.data.qvel[:] = 0.0
        mujoco.mj_forward(self.model, self.data)
        img = self.render_fp()
        self.data.qpos[:] = saved_qpos
        self.data.qvel[:] = saved_qvel
        mujoco.mj_forward(self.model, self.data)
        return img

    def render_highres_overview(self, out_path: Path) -> None:
        """Render clean composite figure of the MuJoCo 6.0m x 4.0m P-Loop + onboard FPV inset."""
        import matplotlib
        matplotlib.use("Agg")
        import matplotlib.pyplot as plt
        from matplotlib.patches import FancyBboxPatch

        # Show both barrier & distractor visible in the illustrative twin snapshot
        self.reset(task="T2", start_pose=np.array([-1.65, -1.42, 0.0]), seed=7)
        self.distractor_active = True
        self.model.body_pos[self.distractor_body] = [-0.40, -1.25, 0.28]
        mujoco.mj_forward(self.model, self.data)

        r_iso = mujoco.Renderer(self.model, height=540, width=900)
        r_iso.update_scene(self.data, camera="iso_cam")
        iso_img = r_iso.render().copy()

        r_fp = mujoco.Renderer(self.model, height=180, width=240)
        r_fp.update_scene(self.data, camera="front_cam")
        fp_img = r_fp.render().copy()

        r_iso.close()
        r_fp.close()

        fig, ax = plt.subplots(figsize=(7.6, 4.4), dpi=220)
        ax.imshow(iso_img)
        ax.axis("off")

        # Clean editorial annotations matching slides.tex palette (simNavy / simBlue / simOrange)
        bbox_navy = dict(boxstyle="round,pad=0.25", fc="#0B256B", ec="none", alpha=0.88)
        bbox_blue = dict(boxstyle="round,pad=0.25", fc="#0066B3", ec="none", alpha=0.88)
        bbox_org  = dict(boxstyle="round,pad=0.25", fc="#EE5A00", ec="none", alpha=0.92)
        bbox_grn  = dict(boxstyle="round,pad=0.25", fc="#167942", ec="none", alpha=0.90)

        ax.text(145, 415, "Zone A: Start\n(JetAuto AMR)", color="white", fontsize=8.5, fontweight="bold", ha="center", bbox=bbox_blue)
        ax.text(395, 315, "Movable Barrier [T2]\n(Shortcut 5.6 m)", color="white", fontsize=8.0, fontweight="bold", ha="center", bbox=bbox_org)
        ax.text(395, 455, "Junction B + Distractor D [T3]", color="white", fontsize=8.0, fontweight="bold", ha="center", bbox=bbox_org)
        ax.text(535, 118, "Zone C: Goal $o_g$", color="white", fontsize=8.5, fontweight="bold", ha="center", bbox=bbox_grn)
        ax.text(760, 245, "Outer Detour\n(9.3 m, 2 Blind 90°)", color="white", fontsize=8.0, fontweight="bold", ha="center", bbox=bbox_navy)

        # Onboard FPV camera inset (top-left)
        inset = ax.inset_axes([0.025, 0.65, 0.27, 0.31])
        inset.imshow(fp_img)
        inset.set_xticks([])
        inset.set_yticks([])
        for spine in inset.spines.values():
            spine.set_edgecolor("#0B256B")
            spine.set_linewidth(1.8)
        inset.set_title("Onboard Astra RGB ($o_t$)", fontsize=7.5, fontweight="bold", color="#0B256B", pad=3,
                        bbox=dict(boxstyle="round,pad=0.18", fc="white", ec="#CBD5E1", alpha=0.95))

        plt.tight_layout(pad=0.08)
        fig.savefig(out_path, dpi=220, bbox_inches="tight", pad_inches=0.03)
        plt.close(fig)

    def close(self) -> None:
        try:
            self.fp_renderer.close()
        except Exception:
            pass
