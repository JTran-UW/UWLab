# Copyright (c) 2024-2026, The UW Lab Project Developers. (https://github.com/uw-lab/UWLab/blob/main/CONTRIBUTORS.md).
# All Rights Reserved.
#
# SPDX-License-Identifier: BSD-3-Clause

"""Real UR5e backend (robodiff env, Python 3.9).

Reuses the deployment path of diffusion_policy's ``eval_real_robot_real2sim.py``: the same RealEnv, cameras, colour
settings, sim-FOV crops, 19/25-D state, OSC targets (delta applied to the pose at execution time, workspace clip) and
OSC error clip; those helpers are imported from the script, not copied.

reset(): opens the gripper, drives the arm to a reset pose (sampled from ``reset_joints``, else the init pose), then
waits for the operator to place the peg / hole (keys in the window: c = start, r = new pose, q = quit) and starts
recording. step(): normalized action -> env units -> absolute target from the current joints -> OSC; waits out the
1/frequency cycle and returns the next obs. Space toggles the operator success label (off at every reset): every step
from the press on is recorded as info["operator_success"] = 1 until it is pressed again. Episodes end at max_steps ("timeout"), on the operator's s / r / q
("aborted"; r also marks it for discard, q raises QuitRequested at the next reset), or on a joint speed above ``max_joint_vel`` or a dead
controller ("terminated").
"""

from __future__ import annotations

import contextlib
import importlib
import json
import os
import pathlib
import sys
import time

import numpy as np

from .base import RLEnv, StepResult

# FlashSAC env-unit action bounds of the vision policies (agents/flashsac_cfg.py SYSID_EXPERT_P99_ACTION_BOUNDS)
DEFAULT_ACTION_SCALE = (17.04, 16.88, 27.88, 16.03, 20.52, 6.46, 11.53)
KEY_START, KEY_STOP, KEY_QUIT, KEY_REPOSE, KEY_LABEL = ord("c"), ord("s"), ord("q"), ord("r"), ord(" ")


class QuitRequested(Exception):
    """The operator pressed q."""


def _floats(s):
    if s is None or s == "":
        return None
    return tuple(float(x) for x in (s.split(",") if isinstance(s, str) else s))


def load_eval_helpers(dp_root: str):
    """The real2sim eval script (crops, state, targets) and RealEnv's module, from the diffusion_policy checkout."""
    root = os.path.expanduser(dp_root)
    if root not in sys.path:
        sys.path.insert(0, root)
    return importlib.import_module("eval_real_robot_real2sim")


class CvKeys:
    """Live view + key polling in an OpenCV window (the eval script's 'Real2Sim Policy' window)."""

    def __init__(self, show: bool = True, window: str = "Real-world RL"):
        import cv2

        self.cv2, self.show, self.window = cv2, show, window

    def __call__(self, frame=None) -> int:
        if self.show and frame is not None:
            self.cv2.imshow(self.window, frame[..., ::-1])
        return self.cv2.pollKey() if self.show else -1

    def display(self, frame) -> None:
        """Refresh the window; any key pressed meanwhile is dropped."""
        self(frame)

    def close(self) -> None:
        if self.show:
            self.cv2.destroyAllWindows()


class RealUR5eEnv(RLEnv):
    def __init__(self, policy_spec: str, output_dir: str, robot_ip: str = "192.168.1.10",
                 dp_root: str = "~/Documents/Github/diffusion_policy", side_serial: str = "832112070487",
                 wrist_serial: str = "746112060198", crop: str = "sim", side_window: str = "", wrist_window: str = "",
                 sim_fx: str = "", side_color: str = "45,120,6400", wrist_color: str = "40,125,4900",
                 frequency: float = 10.0, max_steps: int = 160, pos_lo=(0.25, -0.10, 0.12), pos_hi=(0.65, 0.45, 0.50),
                 osc_error_clip=(0.05, 0.3), action_scale=DEFAULT_ACTION_SCALE, action_bias=None,
                 reset_joints: str | None = None, reset_pose=None, reset_seed: int = 0, reset_tol: float = 0.02,
                 reset_timeout: float = 20.0, init_joints: bool = True, max_joint_vel: float = 2.0,
                 ask_success: bool = False, start_delay: float = 1.0, dry_run: bool = False, show: bool = True,
                 gripper_open_wait: float = 1.0, stall_window: float = 1.0, stall_eps: float = 0.002, backend=None,
                 keys=None, clock=None):
        self.e2s = load_eval_helpers(dp_root)
        spec = json.load(open(os.path.expanduser(policy_spec)))
        self.e2s.SIM_RES = int(spec["inputs"]["image"]["shape"][-1])  # crop / resize size follows the policy (64 or 128)
        self.arm_joints_only = self.e2s.state_layout(spec)
        fx = _floats(sim_fx)
        self.sim_fx = ({"side": fx[0], "wrist": fx[1]} if fx else
                       {n: spec["cameras"][f"{n}_camera"]["intrinsic_matrix_env0"][0][0] for n in ("side", "wrist")})
        self.image_shape = (6, self.e2s.SIM_RES, self.e2s.SIM_RES)
        self.state_dim = int(spec["inputs"]["state"]["shape"][0])
        self.action_dim = 7
        self.max_steps, self.dt = int(max_steps), 1.0 / float(frequency)
        self.pos_lo, self.pos_hi = np.asarray(pos_lo, dtype=np.float64), np.asarray(pos_hi, dtype=np.float64)
        self.action_scale = np.asarray(action_scale, dtype=np.float32)
        self.action_bias = np.zeros(7, np.float32) if action_bias is None else np.asarray(action_bias, np.float32)
        self.max_joint_vel, self.reset_tol, self.reset_timeout = max_joint_vel, reset_tol, reset_timeout
        self.ask_success, self.start_delay, self.dry_run = ask_success, start_delay, dry_run
        self.gripper_open_wait = float(gripper_open_wait)
        self.stall_window, self.stall_eps, self._reset_err = float(stall_window), float(stall_eps), np.zeros(6)
        self.output_dir = pathlib.Path(os.path.expanduser(output_dir))
        self.output_dir.mkdir(parents=True, exist_ok=True)
        self.keys = keys if keys is not None else CvKeys(show)
        self.clock = clock if clock is not None else _Clock(self.e2s)
        self.rng = np.random.default_rng(reset_seed)
        self.prev_action, self._gripper_close, self._text, self._vis = np.zeros(7, np.float32), False, "", None
        self.reset_poses = self._load_reset_poses(reset_joints)
        if reset_pose is not None:  # one fixed start pose (6 arm joints, rad), driven to before every episode
            assert self.reset_poses is None, "give reset_joints or reset_pose, not both"
            self.reset_poses = np.asarray(reset_pose, dtype=np.float64).reshape(1, 6)
        self._stack = contextlib.ExitStack()
        self.env = backend if backend is not None else self._make_backend(
            robot_ip, side_serial, wrist_serial, frequency, _floats(osc_error_clip), init_joints and not dry_run)
        self._setup_cameras(spec, crop, side_window, wrist_window, side_serial, wrist_serial,
                            {"side": _floats(side_color), "wrist": _floats(wrist_color)})
        self.gripper = None if self.arm_joints_only else self.e2s.GripperReader(robot_ip)
        self._quit = False
        self._active = False
        self._ep_info: dict = {}

    # ---------------------------------------------------------------- setup
    def _make_backend(self, robot_ip, side_serial, wrist_serial, frequency, clip, init_joints):
        from multiprocessing.managers import SharedMemoryManager

        from diffusion_policy.real_world.real_env import RealEnv

        root = os.path.expanduser(os.path.dirname(self.e2s.__file__))
        configs = [json.load(open(os.path.join(root, "diffusion_policy/real_world/realsense_config", f)))
                   for f in ("435_side.json", "415_wrist.json")]
        clip_pos = clip[0] if clip and clip[0] > 0 else None
        clip_rot = clip[1] if clip and clip[1] > 0 else None
        shm = self._stack.enter_context(SharedMemoryManager())
        return self._stack.enter_context(RealEnv(
            output_dir=str(self.output_dir / "real_env"), robot_ip=robot_ip, frequency=frequency, n_obs_steps=1,
            obs_image_resolution=(640, 480), video_capture_resolution=(640, 480), obs_float32=False,
            action_mode="cartesian", osc_error_delta_pos=clip_pos, osc_error_delta_rot=clip_rot,
            init_joints=init_joints, enable_multi_cam_vis=False, record_raw_video=True, rolling_action_buffer=False,
            camera_serial_numbers=[side_serial, wrist_serial], camera_configs=configs, thread_per_video=3,
            video_crf=21, shm_manager=shm))

    def _setup_cameras(self, spec, crop, side_window, wrist_window, side_serial, wrist_serial, colors):
        for name, serial in (("side", side_serial), ("wrist", wrist_serial)):
            cam = self.env.realsense.cameras[serial]
            if colors[name] is None:
                cam.set_exposure()
                cam.set_white_balance()
            else:
                exposure, gain, wb = colors[name]
                cam.set_exposure(exposure=exposure, gain=gain)
                cam.set_white_balance(white_balance=wb)
        self.clock.sleep(2.0)
        intr = self.env.realsense.get_intrinsics()
        windows = {"side": _floats(side_window), "wrist": _floats(wrist_window)}
        self.crops = {n: self.e2s.make_crop(intr[i], (640, 480), self.sim_fx[n], crop, windows[n])[0]
                      for i, n in enumerate(("side", "wrist"))}
        json.dump({"crop_mode": crop, "crops": self.crops, "sim_fx": self.sim_fx, "colors": colors,
                   "intrinsics": np.asarray(intr).tolist(), "action_scale": self.action_scale.tolist(),
                   "reset_poses": len(self.reset_poses) if self.reset_poses is not None else 0},
                  open(self.output_dir / "real_env_setup.json", "w"), indent=2)

    def _load_reset_poses(self, path):
        """(N, 6) arm joint poses whose wrist position (sim base frame) is inside the target workspace."""
        if not path:
            return None
        q = np.load(os.path.expanduser(path))
        q = np.asarray(q["arm_joint_pos"] if hasattr(q, "files") else q, dtype=np.float64).reshape(-1, 6)
        pos = np.stack([self.e2s.real_ee_pose_to_sim(x)[0] for x in q])
        ok = np.all((pos >= self.pos_lo) & (pos <= self.pos_hi), axis=1)
        if not ok.any():
            raise ValueError(f"none of the {len(q)} reset poses in {path} has its wrist inside the workspace")
        print(f"[real] {int(ok.sum())} of {len(q)} reset poses inside the workspace", flush=True)
        return q[ok]

    # ---------------------------------------------------------------- obs / control
    def _crops(self, o):
        side = self.e2s.crop_resize(o["front_rgb"][-1], self.crops["side"])
        wrist = self.e2s.crop_resize(o["side_rgb"][-1], self.crops["wrist"])
        return side, wrist

    def _obs(self) -> tuple[dict, np.ndarray]:
        o = self.env.get_obs()
        side, wrist = self._crops(o)
        image = np.concatenate([side.transpose(2, 0, 1), wrist.transpose(2, 0, 1)], axis=0)
        q = np.asarray(o["arm_joint_pos"][-1], dtype=np.float64)
        finger = self.gripper.finger_joint(self._gripper_close) if self.gripper is not None else 0.0
        state = self.e2s.make_state(self.prev_action, q, finger, self.arm_joints_only)
        self._vis = self._render(side, wrist)
        return {"image": np.ascontiguousarray(image, dtype=np.uint8), "state": state}, q

    PANEL_LINES, LINE_H, FONT_SCALE = 8, 20, 0.5

    def _render(self, side, wrist) -> np.ndarray:
        """Cameras over a fixed-height text panel: self._text lines word-wrapped to the window width; lines starting
        with '>' are key choices (drawn in yellow, without the '>')."""
        import cv2

        vis = self.e2s.inputs_vis(side, wrist, text=None)
        w = vis.shape[1]
        rows = []
        for line in str(self._text).split("\n"):
            key = line.startswith(">")
            words, cur = (line[1:].strip() if key else line).split(" "), ""
            for word in words:
                cand = f"{cur} {word}".strip()
                if cur and cv2.getTextSize(cand, cv2.FONT_HERSHEY_SIMPLEX, self.FONT_SCALE, 1)[0][0] > w - 16:
                    rows.append((cur, key))
                    cur = ("   " if key else "") + word
                else:
                    cur = cand
            rows.append((cur, key))
        if len(rows) > self.PANEL_LINES:
            rows = rows[: self.PANEL_LINES - 1] + [("...", False)]
        panel = np.zeros((self.PANEL_LINES * self.LINE_H + 8, w, 3), dtype=vis.dtype)
        for i, (text, key) in enumerate(rows):
            cv2.putText(panel, text, (8, (i + 1) * self.LINE_H), cv2.FONT_HERSHEY_SIMPLEX, self.FONT_SCALE,
                        (255, 220, 0) if key else (255, 255, 255), 1, cv2.LINE_AA)
        return np.concatenate([vis, panel], axis=0)

    def _qd(self) -> np.ndarray:
        return np.asarray(self.env.get_robot_state()["ActualQd"], dtype=np.float64)

    def _joint_speed(self) -> float:
        return float(np.max(np.abs(self._qd())))

    def _robot_alive(self) -> bool:
        robot = getattr(self.env, "robot", None)
        return robot is None or not hasattr(robot, "is_alive") or bool(robot.is_alive())

    def to_env(self, action: np.ndarray) -> np.ndarray:
        return (np.clip(np.asarray(action, np.float32), -1.0, 1.0) * self.action_scale + self.action_bias).astype(
            np.float32)

    # ---------------------------------------------------------------- episode
    def _move_to(self, q_target) -> bool:
        """Drive the arm (gripper open) to q_target through the controller's joint-target OSC; True when settled."""
        if self.dry_run:
            return True
        self.env.robot.joint_torque_control(target_joints=np.asarray(q_target, np.float64), close_gripper=False)
        t0 = self.clock.time()
        hist, settled, why = [], False, "timeout"
        while self.clock.time() - t0 < self.reset_timeout:
            now = self.clock.time()
            q = np.asarray(self.env.get_robot_state()["ActualQ"], dtype=np.float64)
            err, speed = float(np.max(np.abs(q - q_target))), self._joint_speed()
            self._reset_err = q - np.asarray(q_target)
            if err < self.reset_tol and speed < 0.05:
                settled, why = True, "settled"
                break
            hist.append((now, err))
            old = [e for t, e in hist if t <= now - self.stall_window]
            if old and old[-1] - err < self.stall_eps and speed < 0.05:
                why = "stalled"  # the controller's steady-state error: waiting longer will not help
                break
            self._text = (f"{getattr(self, '_status', '')}moving to reset pose: err "
                          f"{np.degrees(np.max(np.abs(q - q_target))):.1f} deg\n"
                          f"(c / r once the arm settles; q = quit works now)")
            self._obs()
            if self.keys(self._vis) == KEY_QUIT:
                self._quit, why = True, "interrupted by q"
                break
            self.clock.sleep(self.dt)
        print(f"[real] reset move {why} after {self.clock.time() - t0:.1f} s: err deg "
              f"{np.round(np.degrees(self._reset_err), 2).tolist()} (tol {np.degrees(self.reset_tol):.1f})", flush=True)
        return settled

    operator_review = True  # the actor holds each episode until the operator keeps (c / q) or discards (r) it

    def await_operator(self, pending: bool = False, can_start: bool = True, status: str = "") -> dict:
        """Drive the arm to a reset pose, then wait for the operator: c = start (keeps the held episode), r = discard
        the held episode and re-drive the arm, q = quit (keeps it). Returns {"discard": bool, "quit": bool}."""
        discard = False
        while True:
            if self.reset_poses is not None:
                k = int(self.rng.integers(len(self.reset_poses)))
                q_reset, pose_id = self.reset_poses[k], k
            else:
                q_reset, pose_id = None, -1
            self._status = status
            settled = self._move_to(q_reset) if q_reset is not None else True
            if self._quit and can_start:  # q during the move: last prompt (keep / discard the held episode)
                can_start, status = False, status + "QUIT requested\n"
            nxt = "start next episode" if can_start else "finish"
            if pending and not discard:
                menu = [f"> c = KEEP last episode + {nxt}", "> r = DISCARD last episode + re-pose",
                        "> q = KEEP last episode + quit"]
            else:
                menu = [f"> c = {'start' if can_start else 'finish'}", "> r = re-pose", "> q = quit"]
                if pending:
                    status = status + "last episode DISCARDED\n"
            off = "" if settled else f" NOT settled (err {np.degrees(np.abs(self._reset_err).max()):.1f} deg)"
            self._text = "\n".join([f"{status}reset pose {pose_id}{off}: place peg/hole",
                                     *menu])
            key = -1
            while key not in (KEY_START, KEY_REPOSE, KEY_QUIT):
                self._obs()
                key = self.keys(self._vis)
                if key not in (KEY_START, KEY_REPOSE, KEY_QUIT):
                    self.clock.sleep(self.dt)
            if key == KEY_REPOSE:
                discard = discard or pending
                continue
            self._pose_id, self._settled = pose_id, settled
            if key == KEY_QUIT:
                self._quit = True
            return {"discard": discard, "quit": key == KEY_QUIT or self._quit}

    def show_status(self, text: str) -> None:
        """Live camera view with a status line (e.g. while the learner trains); keys are ignored."""
        self._text = text
        self._obs()
        self.keys(self._vis)

    def start_episode(self) -> dict:
        self.prev_action = np.zeros(7, dtype=np.float32)
        self._gripper_close = False
        self._ep_info = {"reset_pose_id": self._pose_id, "reset_settled": self._settled,
                         "reset_err_max_deg": float(np.degrees(np.abs(self._reset_err).max())),
                         "real_episode_id": int(getattr(getattr(self.env, "replay_buffer", None), "n_episodes", -1)),
                         "dry_run": self.dry_run}
        t_wall = self.clock.wall() + self.start_delay
        self.t_start = self.clock.time() + self.start_delay
        self.env.start_episode(t_wall)
        self.clock.wait_wall(t_wall - 1 / 30)
        self.t, self._overruns, self._active = 0, 0, True
        self._label, self._toggles, self.discard_requested = False, 0, False
        self._text = "episode"
        obs, _ = self._obs()
        return obs

    def reset(self) -> dict:
        """await_operator + start_episode (no held episode): QuitRequested on q."""
        if self._quit:
            raise QuitRequested
        self.prev_action = np.zeros(7, dtype=np.float32)
        self._gripper_close = False
        if self.await_operator()["quit"]:
            raise QuitRequested
        return self.start_episode()

    def step(self, action: np.ndarray) -> StepResult:
        assert self._active, "step() before reset()"
        action_env = self.to_env(action)
        q_now = np.asarray(self.env.get_robot_state()["ActualQ"], dtype=np.float64)
        target = self.e2s.target_from_action(q_now, action_env, self.pos_lo, self.pos_hi)
        self._gripper_close = bool(action_env[6] < 0)
        if not self.dry_run:
            self.env.exec_actions(actions=np.concatenate([target, action_env[6:7]])[None],
                                  timestamps=np.array([self.clock.wall() + 0.01]), obs_actions=action_env[None])
        self.prev_action = action_env
        self.t += 1
        key = self.keys(self._vis)
        if key == KEY_LABEL:
            self._label, self._toggles = not self._label, self._toggles + 1
        t_end = self.t_start + self.t * self.dt
        overrun = max(0.0, self.clock.time() - t_end)
        self._overruns += overrun > 0
        self.clock.wait(t_end)
        self._text = (f"step {self.t}/{self.max_steps}{' DRY' if self.dry_run else ''} grip "
                      f"{'C' if self._gripper_close else 'O'}  LABEL: {'SUCCESS' if self._label else '-'}\n"
                      f"> space = toggle label | r = stop + DISCARD | s = stop | q = stop + quit")
        obs, q_obs = self._obs()
        qd = self._qd()
        speed = float(np.max(np.abs(qd)))
        info = {"action_env": action_env, "target_real": target, "q_exec": q_now, "q_obs": q_obs, "qd": qd,
                "joint_speed": speed, "overrun": overrun, "operator_success": self._label}
        end = None
        if not self._robot_alive() or speed > self.max_joint_vel:
            end = "terminated"
            print(f"[real] safety stop at step {self.t}: joint speed {speed:.2f} rad/s, controller alive "
                  f"{self._robot_alive()}", flush=True)
        elif key in (KEY_STOP, KEY_QUIT, KEY_REPOSE):
            end = "aborted"
            self._quit = key == KEY_QUIT
            self.discard_requested = key == KEY_REPOSE
        elif self.t >= self.max_steps:
            end = "timeout"
        if end is None:
            return StepResult(obs, False, None, info)
        self._finish(end)
        return StepResult(obs, True, end, info)

    def _open_gripper(self) -> None:
        """Hold the arm at its current joints and open the gripper, then wait for it to finish opening."""
        self._gripper_close = False
        if self.dry_run:
            return
        q = np.asarray(self.env.get_robot_state()["ActualQ"], dtype=np.float64)
        self.env.robot.joint_torque_control(target_joints=q, close_gripper=False)
        t0 = self.clock.time()
        while self.clock.time() - t0 < self.gripper_open_wait:
            self._text = "episode ended: opening gripper"
            self._obs()
            if hasattr(self.keys, "display"):
                self.keys.display(self._vis)
            self.clock.sleep(self.dt)

    def _finish(self, end_reason: str) -> None:
        self.env.end_episode()
        self._active = False
        self._open_gripper()
        self._ep_info.update(end_reason=end_reason, steps=self.t, overruns=self._overruns,
                             operator_label_toggles=self._toggles)
        if self.ask_success:
            self._text = "success? y / n (u = unsure)"
            key = -1
            while key not in (ord("y"), ord("n"), ord("u")):
                self._obs()
                key = self.keys(self._vis)
                self.clock.sleep(self.dt)
            self._ep_info["operator_success"] = {ord("y"): 1, ord("n"): 0, ord("u"): -1}[key]

    def episode_info(self) -> dict:
        return dict(self._ep_info)

    def close(self) -> None:
        if self._active:
            self.env.end_episode()
            self._active = False
        self._stack.close()
        if hasattr(self.keys, "close"):
            self.keys.close()


class _Clock:
    """Real time (precise_wait from diffusion_policy); tests substitute a simulated clock."""

    def __init__(self, e2s):
        self._precise_wait = e2s.precise_wait

    def time(self) -> float:
        return time.monotonic()

    def wall(self) -> float:
        return time.time()

    def wait(self, t_monotonic: float) -> None:
        self._precise_wait(t_monotonic)

    def wait_wall(self, t_wall: float) -> None:
        self._precise_wait(t_wall, time_func=time.time)

    def sleep(self, s: float) -> None:
        time.sleep(s)
