# Copyright (c) 2024-2026, The UW Lab Project Developers. (https://github.com/uw-lab/UWLab/blob/main/CONTRIBUTORS.md).
# All Rights Reserved.
#
# SPDX-License-Identifier: BSD-3-Clause

"""Tests for the real UR5e backend (envs/real.py) that never touch the robot: a fake RealEnv backend + simulated clock.

    (robodiff)$ python test_real_env.py --eval_dir <real2sim_eval run> --policy_spec <export>/spec.json \
                    [--export_ts <export>/policy_ts.pt] [--published <policy_000000.pt> --export_live <live policy_ts.pt>]

replay_*  : six recorded real episodes of eval_real_robot_real2sim.py replayed through RealUR5eEnv (raw camera videos +
            logged joints): state, image and target must reproduce what the eval script fed / sent.
episode_* : episode semantics on a synthetic backend (timeout, dry run, operator stop / quit, safety stop, reset poses,
            operator label, cycle timing).
actor_*   : the actor writes protocol episodes from the real backend with a published policy.
"""

from __future__ import annotations

import argparse
import json
import os
import sys
import tempfile
import time
import traceback

import numpy as np

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
from envs.real import KEY_LABEL, KEY_QUIT, KEY_REPOSE, KEY_START, KEY_STOP, QuitRequested, RealUR5eEnv  # noqa: E402

SIDE, WRIST = "832112070487", "746112060198"


class SimClock:
    def __init__(self):
        self.now, self.offset = 1000.0, 1.7e9

    def time(self):
        return self.now

    def wall(self):
        return self.now + self.offset

    def wait(self, t):
        self.now = max(self.now, t)

    def wait_wall(self, t):
        self.wait(t - self.offset)

    def sleep(self, s):
        self.now += s


class Keys:
    """Returns scripted keys by call index (reset's start key is call 0); records the frames shown."""

    def __init__(self, script=None):
        self.script, self.n, self.frames = dict(script or {}), 0, 0

    def __call__(self, frame=None):
        self.frames += frame is not None
        k = self.script.get(self.n, -1)
        self.n += 1
        return k


class Cam:
    def __init__(self):
        self.calls = []

    def set_exposure(self, **kw):
        self.calls.append(("exposure", kw))

    def set_white_balance(self, **kw):
        self.calls.append(("wb", kw))


class FakeBackend:
    """RealEnv stand-in: frames / joints from callables of the step index; first-order joint servo for resets."""

    def __init__(self, intrinsics, frames, joints, clock, speed=None, alive=None, exec_offset=0.0):
        self.realsense = type("RS", (), {})()
        self.realsense.cameras = {SIDE: Cam(), WRIST: Cam()}
        self.realsense.get_intrinsics = lambda: np.asarray(intrinsics)
        self.robot = type("Robot", (), {})()
        self.robot.joint_torque_control = self._joint_target
        self.robot.is_alive = lambda: alive is None or alive(self.k)
        self.replay_buffer = type("RB", (), {"n_episodes": 0})()
        self.frames, self.joints, self.clock = frames, joints, clock
        self.speed = speed or (lambda k: 0.0)
        self.k, self.q_override, self.q_target = 0, None, None
        self.execs, self.episodes, self.recording = [], [], False
        self.exec_offset = exec_offset  # execution-time joints differ from the (camera-aligned) obs joints

    def _joint_target(self, target_joints, close_gripper):
        self.n_moves = getattr(self, "n_moves", 0) + 1
        self.q_target, self.gripper_open_cmd = np.asarray(target_joints), not close_gripper
        self.q_override = self.joints(self.k) if self.q_override is None else self.q_override

    def _q(self):
        if self.q_target is not None:  # servo toward the reset target (first order, 0.5 s)
            self.q_override = self.q_override + (self.q_target - self.q_override) * 0.2
            return self.q_override
        return np.asarray(self.joints(self.k), dtype=np.float64)

    def get_obs(self):
        side, wrist = self.frames(self.k)
        return {"front_rgb": side[None], "side_rgb": wrist[None], "arm_joint_pos": self._q()[None],
                "timestamp": np.array([self.clock.wall()])}

    def get_robot_state(self):
        return {"ActualQ": self._q() + self.exec_offset, "ActualQd": np.full(6, self.speed(self.k))}

    def exec_actions(self, actions, timestamps, obs_actions=None):
        self.execs.append((actions[0].copy(), float(timestamps[0]), obs_actions[0].copy()))
        self.k += 1

    def start_episode(self, t):
        assert not self.recording
        self.recording, self.q_target, self.q_override = True, None, None
        self.episodes.append(t)

    def end_episode(self):
        assert self.recording
        self.recording = False
        self.replay_buffer.n_episodes += 1


class Tests:
    def __init__(self, a):
        self.a = a
        self.crops_meta = json.load(open(os.path.join(a.eval_dir, "crops.json")))
        self.intr = self.crops_meta["intrinsics"]
        self.tmp = tempfile.mkdtemp(prefix="realenv_")

    def make(self, backend, keys, clock, **kw):
        kw.setdefault("output_dir", os.path.join(self.tmp, f"out{np.random.randint(1e9)}"))
        return RealUR5eEnv(policy_spec=self.a.policy_spec, backend=backend, keys=keys, clock=clock, **kw)

    def synthetic(self, clock, speed=None, alive=None, q0=None, exec_offset=0.0):
        q0 = np.radians([16.85, -79.74, 99.80, -114.68, -91.09, 20.43]) if q0 is None else q0
        rng = np.random.default_rng(0)
        frame = rng.integers(0, 256, (480, 640, 3), dtype=np.uint8)
        return FakeBackend(self.intr, lambda k: (frame, frame[:, ::-1].copy()),
                           lambda k: q0 + 0.001 * k, clock, speed, alive, exec_offset)

    # ------------------------------------------------------------------ replay of recorded real episodes
    def _replay(self, ep):
        import cv2

        d = os.path.join(self.a.eval_dir, "episodes", f"{ep:03d}")
        r = np.load(os.path.join(d, "rollout.npz"))
        vids = [cv2.VideoCapture(os.path.join(self.a.eval_dir, "videos", str(ep), f"{i}.mp4")) for i in (0, 1)]
        frames = []
        for v in vids:
            fs = []
            while True:
                ok, f = v.read()
                if not ok:
                    break
                fs.append(f[..., ::-1].copy())  # BGR -> RGB as RealEnv delivers
            frames.append(fs)
        T, n = len(r["state"]), min(len(f) for f in frames)
        ts = r["timestamp"] - r["timestamp"][0]
        q = r["q_arm"]
        e2s_crop = None

        def frames_at(shift):
            return lambda k: tuple(f[min(n - 1, shift + int(round(ts[min(k, T - 1)] * 30)))] for f in frames)

        # frame offset of step 0 in the 30 fps video: the shift that best reproduces the logged step-0 image
        clock = SimClock()
        env = self.make(FakeBackend(self.intr, frames_at(0), lambda k: q[min(k, T - 1)], clock), Keys({0: KEY_START}),
                        clock, crop=self.crops_meta["crop_mode"])
        e2s_crop = env._crops

        def img_err(shift, k, swap=False):
            side, wrist = frames_at(shift)(k)
            if swap:
                side, wrist = wrist, side
            s, w = e2s_crop({"front_rgb": side[None], "side_rgb": wrist[None]})
            im = np.concatenate([s.transpose(2, 0, 1), w.transpose(2, 0, 1)])
            return float(np.abs(im.astype(np.int16) - r["image"][k].astype(np.int16)).mean())

        shift = min(range(0, 40), key=lambda s: img_err(s, 0))
        backend = FakeBackend(self.intr, frames_at(shift), lambda k: q[min(k, T - 1)], clock)
        env = self.make(backend, Keys({0: KEY_START}), clock, crop=self.crops_meta["crop_mode"])
        assert env.crops == {k: tuple(v) for k, v in self.crops_meta["crops"].items()}, (env.crops, self.crops_meta)
        obs = env.reset()
        st_err, img_errs, swap_errs, tgt_pos, tgt_rot = [], [], [], [], []
        from scipy.spatial.transform import Rotation as R

        def best_err(k, swap=False):  # nearest of +-2 video frames (30 fps capture vs 10 Hz obs timing jitter)
            c = shift + int(round(ts[k] * 30))
            out = []
            for j in range(max(0, c - 2), min(n, c + 3)):
                side, wrist = frames[0][j], frames[1][j]
                if swap:
                    side, wrist = wrist, side
                s_, w_ = e2s_crop({"front_rgb": side[None], "side_rgb": wrist[None]})
                im = np.concatenate([s_.transpose(2, 0, 1), w_.transpose(2, 0, 1)])
                out.append(float(np.abs(im.astype(np.int16) - r["image"][k].astype(np.int16)).mean()))
            return min(out)

        for k in range(T):
            assert np.array_equal(obs["state"][7:], r["state"][k][7:]), (ep, k)  # joints + EE pose: bitwise
            st_err.append(float(np.abs(obs["state"][:7] - r["state"][k][:7]).max()))
            img_errs.append(best_err(k))
            swap_errs.append(best_err(k, swap=True))
            a = (r["action_env"][k] - env.action_bias) / env.action_scale
            res = env.step(a)
            ae = res.info["action_env"]
            assert np.allclose(res.info["target_real"], env.e2s.target_from_action(q[k], ae, env.pos_lo, env.pos_hi))
            if k + 1 < T:  # the logged target used an unlogged execution-time joint read: bracket it by q[k], q[k+1]
                best = min(((lambda c: (float(np.abs(c[:3] - r["target_real"][k][:3]).max()),
                                         float((R.from_rotvec(c[3:]) * R.from_rotvec(r["target_real"][k][3:]).inv())
                                               .magnitude())))(env.e2s.target_from_action(
                                                   (1 - al) * q[k] + al * q[k + 1], ae, env.pos_lo, env.pos_hi))
                             for al in np.linspace(0, 1, 21)), key=lambda e: e[0] + 0.05 * e[1])
                tgt_pos.append(best[0])
                tgt_rot.append(best[1])
            obs = res.obs
            if res.done:
                break
        return dict(T=T, steps=k + 1, end=res.end_reason, shift=shift, prev_act_err=max(st_err),
                    img=float(np.mean(img_errs)), img_max=float(np.max(img_errs)), swap=float(np.mean(swap_errs)),
                    tgt_p50_mm=1000 * float(np.median(tgt_pos)), tgt_p50_deg=float(np.degrees(np.median(tgt_rot))),
                    tgt_max_mm=1000 * max(tgt_pos), tgt_max_deg=float(np.degrees(max(tgt_rot))), execs=len(backend.execs))

    def test_replay_recorded_real_episodes(self):
        rows = []
        for ep in range(len(os.listdir(os.path.join(self.a.eval_dir, "episodes")))):
            m = self._replay(ep)
            assert m["prev_act_err"] < 1e-4, m
            assert m["img"] < 4.5 and m["img_max"] < 12 and m["swap"] > 10 * m["img"], m  # crf-21 video vs wrong cams
            # target vs logged is reported, not asserted: the logged target used an unlogged execution-time joint
            # read; the target code path itself is asserted per step (target_from_action of the exec joints)
            rows.append(f"ep{ep}: {m['steps']} steps; state[7:] bitwise, prev action err {m['prev_act_err']:.1e}; "
                        f"image |diff| {m['img']:.2f}/255 (max {m['img_max']:.1f}; swapped cams {m['swap']:.1f}); "
                        f"target vs logged (exec read bracketed) median {m['tgt_p50_mm']:.2f} mm / "
                        f"{m['tgt_p50_deg']:.2f} deg, max {m['tgt_max_mm']:.1f} mm / {m['tgt_max_deg']:.1f} deg")
        return "\n      " + "\n      ".join(rows)

    def test_replay_policy_parity(self):
        """Logged action_env == the export's output on the logged obs; the learner-published live policy == the live
        export on the same real obs (deterministic mean)."""
        import torch

        torch.set_num_threads(4)
        out = []
        r = np.load(os.path.join(self.a.eval_dir, "episodes", "000", "rollout.npz"))
        img, st = torch.from_numpy(r["image"]), torch.from_numpy(r["state"])
        if self.a.export_ts:
            ts = torch.jit.load(self.a.export_ts, map_location="cpu").eval()
            with torch.no_grad():
                act = ts(img, st).numpy()
            err = float(np.abs(act - r["action_env"]).max())
            assert err < 1e-4, err
            out.append(f"export policy_ts on logged obs reproduces logged action_env (max {err:.1e})")
        if self.a.published and self.a.export_live:
            pub = torch.jit.load(self.a.published, map_location="cpu").eval()
            live = torch.jit.load(self.a.export_live, map_location="cpu").eval()
            with torch.no_grad():
                a_pub, a_live = pub(img, st).numpy(), live(img, st).numpy()
                mean, std = pub.mean_and_std(img, st)
                act, act_env = pub.act(img[:1], st[:1])
            err = float(np.abs(a_pub - a_live).max())
            assert err < 1e-3, err
            scale = pub.action_scale.numpy()
            clock = SimClock()
            env = self.make(self.synthetic(clock), Keys({0: KEY_START}), clock)
            assert np.allclose(env.action_scale, scale) and np.allclose(env.action_bias, pub.action_bias.numpy()), \
                (env.action_scale, scale)
            assert np.allclose(env.to_env(act[0].numpy()), act_env[0].numpy(), rtol=1e-6, atol=1e-6)
            out.append(f"published StochasticPolicy (torch {torch.__version__}) vs live export on {len(img)} real obs: "
                       f"max |diff| {err:.1e} env units (|a| up to {np.abs(a_live).max():.1f}); env action_scale == "
                       f"policy's; env.to_env(act) == policy act_env")
        assert out, "nothing to compare (pass --export_ts and/or --published/--export_live)"
        return "; ".join(out)

    # ------------------------------------------------------------------ episode semantics (synthetic backend)
    def test_episode_timeout_and_targets(self):
        clock = SimClock()
        b = self.synthetic(clock, exec_offset=0.003)
        keys = Keys({0: KEY_START})
        env = self.make(b, keys, clock)
        obs = env.reset()
        assert np.array_equal(obs["state"][7:13], b.joints(0).astype(np.float32)), "state joints = obs joints"
        assert obs["image"].shape == (6, 64, 64) and obs["image"].dtype == np.uint8 and obs["state"].shape == (19,)
        rng = np.random.default_rng(1)
        t0, n = clock.time(), 0
        while True:
            a = rng.uniform(-1.2, 1.2, 7).astype(np.float32)  # out-of-range actions are clipped
            q_now = b.get_robot_state()["ActualQ"]
            res = env.step(a)
            n += 1
            ae = res.info["action_env"]
            assert np.array_equal(ae, (np.clip(a, -1, 1) * env.action_scale).astype(np.float32))
            assert np.array_equal(res.obs["state"][:7], ae), "prev action in the next state"
            exp_t = env.e2s.target_from_action(q_now, ae, env.pos_lo, env.pos_hi)
            sent, ts, obs_act = b.execs[-1]
            assert np.allclose(sent[:6], exp_t) and sent[6] == ae[6] and np.array_equal(obs_act, ae)
            if res.done:  # the gripper is opened after the last step
                break
            assert abs(clock.time() - (env.t_start + n * env.dt)) < 1e-9, "cycle schedule"
        assert n == 160 and res.end_reason == "timeout" and len(b.execs) == 160 and not b.recording
        assert abs(clock.time() - env.t_start - 16.0 - env.gripper_open_wait) < env.dt + 1e-6 and abs(env.t_start - t0 - 1 / 30) < 1e-5
        info = env.episode_info()
        assert info["end_reason"] == "timeout" and info["steps"] == 160 and info["overruns"] == 0
        return (f"160 steps -> timeout; action clipped to [-1,1] then scaled; next state[:7] == executed env action; "
                f"OSC target == target_from_action(execution-time joints, not the obs joints); 10 Hz schedule exact (16.0 s); recording stopped")

    def test_episode_dry_run_never_commands(self):
        clock = SimClock()
        b = self.synthetic(clock)
        env = self.make(b, Keys({0: KEY_START}), clock, dry_run=True,
                        reset_joints=self._poses_file())
        env.reset()
        for _ in range(5):
            env.step(np.zeros(7, np.float32))
        assert b.execs == [] and b.q_target is None
        return "dry run: no exec_actions and no reset motion (5 steps)"

    def test_episode_operator_stop_and_quit(self):
        clock = SimClock()
        b = self.synthetic(clock)
        env = self.make(b, Keys({0: KEY_START, 50: KEY_STOP, 51: KEY_START, 61: KEY_QUIT}), clock)
        env.reset()
        res = [env.step(np.zeros(7, np.float32)) for _ in range(50)][-1]
        assert res.done and res.end_reason == "aborted" and env.t == 50 and not b.recording
        env.reset()
        res = [env.step(np.zeros(7, np.float32)) for _ in range(10)][-1]
        assert res.done and res.end_reason == "aborted" and env.t == 10
        try:
            env.reset()
            raise AssertionError("expected QuitRequested")
        except QuitRequested:
            pass
        return "s at step 50 -> aborted (50 steps, recording stopped); q -> aborted, next reset raises QuitRequested"

    def test_episode_safety_stop(self):
        clock = SimClock()
        b = self.synthetic(clock, speed=lambda k: 3.0 if k >= 30 else 0.1)
        env = self.make(b, Keys({0: KEY_START}), clock, max_joint_vel=2.0)
        env.reset()
        n = 0
        while True:
            res = env.step(np.zeros(7, np.float32))
            n += 1
            if res.done:
                break
        assert res.end_reason == "terminated" and n == 30, (res.end_reason, n)
        clock2 = SimClock()
        b2 = self.synthetic(clock2, alive=lambda k: k < 12)
        env2 = self.make(b2, Keys({0: KEY_START}), clock2)
        env2.reset()
        n = 0
        while not env2.step(np.zeros(7, np.float32)).done:
            n += 1
        assert n + 1 == 12
        return "joint speed 3 rad/s > 2 -> terminated at step 30; controller death -> terminated at step 12"

    def _poses_file(self):
        e2s = RealUR5eEnv.__init__.__globals__["load_eval_helpers"]("~/Documents/Github/diffusion_policy")
        base = np.radians([16.85, -79.74, 99.80, -114.68, -91.09, 20.43])
        rng = np.random.default_rng(3)
        poses = base + rng.normal(0, 0.15, (20, 6))
        poses[0] = base + np.array([0, 0.9, 0, 0, 0, 0])  # elbow-down: wrist far outside the workspace
        path = os.path.join(self.tmp, "poses.npy")
        np.save(path, poses)
        inside = [bool(np.all((p >= [0.25, -0.10, 0.12]) & (p <= [0.65, 0.45, 0.50])))
                  for p in (e2s.real_ee_pose_to_sim(x)[0] for x in poses)]
        return path if any(inside) else None

    def test_episode_reset_poses(self):
        path = self._poses_file()
        assert path is not None
        clock = SimClock()
        b = self.synthetic(clock)
        settled_targets = []

        def operator(frame=None):  # each time a reset move has settled: 'r' after the first, 'c' after the second
            if not env._text.startswith("reset pose"):  # keys only at the operator prompt, as a person would
                return -1
            if b.n_moves > len(settled_targets):
                settled_targets.append(b.q_target.copy())
                return KEY_REPOSE if len(settled_targets) == 1 else KEY_START
            return -1

        env = self.make(b, operator, clock, reset_joints=path, reset_tol=0.002, reset_seed=5)
        n_ok = len(env.reset_poses)
        assert 0 < n_ok < 20, n_ok
        env.reset()
        info = env.episode_info()
        assert len(settled_targets) == 2 and b.n_moves == 2, (settled_targets, b.n_moves)
        assert info["reset_settled"] and np.array_equal(env.reset_poses[info["reset_pose_id"]], settled_targets[1])
        assert b.gripper_open_cmd is True and b.recording
        clock2 = SimClock()
        b2 = self.synthetic(clock2)
        env2 = self.make(b2, Keys({30: KEY_START}), clock2, reset_joints=path, reset_tol=1e-9, reset_timeout=1.0)
        env2.reset()
        assert env2.episode_info()["reset_settled"] is False
        return (f"{n_ok}/20 reset poses inside the workspace (elbow-down pose rejected); arm driven to a sampled pose "
                f"with the gripper open, settles, 'r' re-samples and moves again, 'c' starts; an unreachable target "
                f"-> reset_settled False after reset_timeout, episode still starts on 'c'")

    def test_reset_stall(self):
        pose = np.radians([16.85, -79.74, 99.80, -114.68, -91.09, 20.43])
        out = []
        for tol in (0.05, 0.02):
            clock = SimClock()
            b = self.synthetic(clock, q0=pose + 0.2)
            servo = b.robot.joint_torque_control
            b.robot.joint_torque_control = lambda target_joints, close_gripper: servo(
                np.asarray(target_joints) + np.array([0, 0, 0, 0, 0, 0.04]), close_gripper)  # stops 2.3 deg short
            env = None
            env = self.make(b, lambda frame=None: KEY_START if "place peg/hole" in env._text else -1, clock,
                            reset_pose=pose.tolist(), reset_tol=tol, reset_timeout=20.0, max_steps=5)
            t0 = clock.time()
            env.reset()
            dt, info = clock.time() - t0, env.episode_info()
            out.append((tol, info["reset_settled"], dt, info["reset_err_max_deg"]))
        (_, s1, dt1, e1), (_, s2, dt2, e2) = out
        assert s1 and dt1 < 3.0 and e1 < np.degrees(0.05), out
        assert not s2 and dt2 < 4.0 and abs(e2 - 2.29) < 0.1, out  # stall detected, not the 20 s timeout
        return (f"arm stopping 2.3 deg short: tol 0.05 rad -> settled after {dt1:.1f} s; tol 0.02 rad -> stall detected, "
                f"NOT settled after {dt2:.1f} s (timeout 20 s); reset_err_max_deg recorded")

    def test_episode_operator_label_and_overrun(self):
        clock = SimClock()
        b = self.synthetic(clock)
        keys = Keys({0: KEY_START})
        env = self.make(b, keys, clock, ask_success=True, max_steps=20)
        env.reset()
        for i in range(20):
            if i == 7:
                clock.sleep(0.25)  # a slow policy step: past the cycle end
            if i == 19:
                keys.script[keys.n + 1] = ord("y")
            res = env.step(np.zeros(7, np.float32))
        info = env.episode_info()
        assert res.done and info["operator_success"] == 1 and info["overruns"] >= 1
        assert res.info["overrun"] == 0.0
        return f"label key y -> operator_success 1; a 0.25 s stall -> {info['overruns']} overrun step(s) counted"

    def test_episode_operator_label_toggle(self):
        from labelers.base import OperatorLabeler, make_labeler

        clock = SimClock()
        b = self.synthetic(clock)
        env = self.make(b, Keys({0: KEY_START, 40: KEY_LABEL, 90: KEY_LABEL, 120: KEY_LABEL, 161: KEY_START}), clock)
        env.reset()
        infos = []
        while True:
            res = env.step(np.zeros(7, np.float32))
            infos.append(res.info)
            if res.done:
                break
        lab = np.array([i["operator_success"] for i in infos])
        want = np.zeros(160, bool)
        want[39:89] = True   # pressed while stepping to t=40, off at t=90, on again at t=120 to the end
        want[119:] = True
        assert np.array_equal(lab, want), np.flatnonzero(lab != want)
        assert env.episode_info()["operator_label_toggles"] == 3
        env.reset()  # the label is off again in the next episode
        assert env.step(np.zeros(7, np.float32)).info["operator_success"] is False
        ep = {"info_operator_success": lab, "action": np.zeros((160, 7), np.float32)}
        reward, success = make_labeler({"type": "operator", "runtime": "host", "gpu": 0}).label(ep)
        assert np.array_equal(success, want.astype(np.uint8)) and np.allclose(reward, 0.1 * want)
        r2, _ = OperatorLabeler(penalty_fn=lambda e: np.full(160, -0.01)).label(ep)
        assert np.allclose(r2, 0.1 * want - 0.01)
        return ("space at steps 40 / 90 / 120 -> label on for steps 40-89 and 120-160, off elsewhere; off again after "
                "reset; operator labeler: success = toggle, reward 0.1 x success (+ penalties)")

    def test_episode_fixed_reset_pose_and_penalties(self):
        from labelers.base import make_labeler
        from labelers.penalties import sim_penalties

        pose = np.radians([16.85, -79.74, 99.80, -114.68, -91.09, 20.43])
        clock = SimClock()
        b = self.synthetic(clock, q0=pose + 0.2)
        keys = Keys()
        env = self.make(b, lambda frame=None: (KEY_START if env._text.startswith("reset pose") else -1), clock,
                        reset_pose=pose.tolist(), reset_tol=0.002, max_steps=5)
        targets = []
        for _ in range(2):
            env.reset()
            targets.append(b.q_target)
            assert b.q_target is None  # start_episode cleared it: the move finished before the episode began
            for _ in range(5):
                res = env.step(np.full(7, -0.5, np.float32))  # gripper commanded closed every step
            assert res.done and b.gripper_open_cmd is True and not env._gripper_close  # opened at the episode end
            assert b.q_target is not None and np.allclose(b.q_target, res.info["q_obs"] + b.exec_offset, atol=1e-6)
        assert b.n_moves == 4 and env.episode_info()["reset_settled"] and env.episode_info()["reset_pose_id"] == 0
        assert np.allclose(np.array(res.info["qd"]), b.speed(0)) and res.info["qd"].shape == (6,)
        # penalties: hand-computed for a 3-step episode, then a safety stop adds -100 x dt on the last step
        a = np.array([[1, 0, 0, 0, 0, 0, 2], [1, 1, 0, 0, 0, 0, 2], [0, 0, 0, 0, 0, 0, 0]], float)
        qd = np.array([[0.1] * 6, [0.0] * 6, [0.2] * 6])
        ep = {"info_action_env": a, "info_qd": qd, "end_reason": "timeout"}
        want = 0.1 * (-1e-4 * np.array([5, 6, 0]) - 1e-3 * np.array([5, 1, 6]) - 1e-2 * np.array([0.06, 0, 0.24]))
        assert np.allclose(sim_penalties(ep), want, atol=1e-7), (sim_penalties(ep), want)
        ep_t = dict(ep, end_reason="terminated")
        assert np.allclose(sim_penalties(ep_t), want + np.array([0, 0, -10.0]), atol=1e-6)
        lab = make_labeler({"type": "operator", "penalties": True})
        r, sc = lab.label(dict(ep, info_operator_success=np.array([0, 1, 1]), action=a))
        assert np.allclose(r, want + 0.1 * np.array([0, 1, 1]), atol=1e-7) and list(sc) == [0, 1, 1]
        return ("reset_pose: arm driven to the same fixed pose before each episode (2 resets); gripper opened at every "
                "episode end with the arm held at its current joints; qd recorded per step; "
                "penalties match a hand computation (action, rate from a_prev=0, joint vel) and a safety stop adds "
                "-10; operator labeler with penalties = 0.1 x label + penalties")

    # ------------------------------------------------------------------ actor writes protocol episodes
    def test_actor_writes_protocol_episodes(self):
        if not self.a.published:
            return "SKIP (no --published policy)"
        import torch

        import protocol
        from actor import run_actor

        root = os.path.join(self.tmp, "queue")
        blob = open(self.a.published, "rb").read()
        protocol.publish_policy(root, 0, lambda f: f.write(blob))
        clock = SimClock()
        b = self.synthetic(clock)
        env = None
        env = self.make(b, lambda frame=None: KEY_START if "place peg/hole" in env._text else -1, clock, max_steps=160)
        torch.manual_seed(0)
        t0 = time.time()
        run_actor(env, root, 2, max_lag=1, policy_timeout=60, log=lambda s: None)
        dt = time.time() - t0
        pol = torch.jit.load(protocol.policy_path(root, 0)).eval()
        for i in range(2):
            ep = protocol.read_episode(root, i)
            T = ep["action"].shape[0]
            assert T == 160 and str(ep["end_reason"]) == "timeout" and ep["image"].shape == (161, 6, 64, 64)
            want = pol.to_env(torch.from_numpy(ep["action"]).clamp(-1, 1)).numpy()
            assert np.allclose(ep["info_action_env"], want, rtol=1e-6, atol=1e-6)
            assert np.array_equal(ep["state"][1:, :7], ep["info_action_env"])
            assert int(ep["ep_steps"]) == 160 and str(ep["ep_end_reason"]) == "timeout"
            assert ep["info_operator_success"].shape == (160,) and not ep["info_operator_success"].any()
            with torch.no_grad():
                m, _ = pol.mean_and_std(torch.from_numpy(ep["image"][:T]), torch.from_numpy(ep["state"][:T]))
            assert float((m - torch.from_numpy(ep["policy_mean"])).abs().max()) < 1e-4
        return (f"2 x 160-step episodes written in {dt:.1f} s ({1000 * dt / 320:.1f} ms/step incl. 2 policy passes); "
                f"info_action_env == policy.to_env(action); next state[:7] == executed action; policy_mean recomputes; "
                f"ep_* fields recorded")

    def _reviewed_run(self, prompt_keys: list, step_keys: dict, max_episodes: int = 10, quit_in_move_after=None):
        """run_actor on the real backend with scripted operator keys: prompt_keys are pressed at successive reset
        prompts; step_keys {(episode k, step t): key} during episodes."""
        import protocol
        from actor import run_actor

        root = os.path.join(self.tmp, f"rev{np.random.randint(1e9)}")
        blob = open(self.a.published, "rb").read()
        for v in range(6):
            protocol.publish_policy(root, v, lambda f: f.write(blob))
        clock = SimClock()
        b = self.synthetic(clock)
        state = {"prompt": 0, "ep": -1}
        env = None

        def keys(frame=None):
            if quit_in_move_after is not None and state["ep"] == quit_in_move_after and "moving to reset pose" in env._text \
                    and not env._active and not state.get("q_sent"):
                state["q_sent"] = True
                return KEY_QUIT
            if "place peg/hole" in env._text:
                k = prompt_keys[state["prompt"]] if state["prompt"] < len(prompt_keys) else KEY_QUIT
                state["prompt"] += 1
                return k
            if env._active:
                return step_keys.get((state["ep"], env.t), -1)  # step() polls keys after advancing t
            return -1

        env = self.make(b, keys, clock, max_steps=5, reset_pose=np.radians([16.85, -79.74, 99.80, -114.68, -91.09,
                                                                             20.43]).tolist(), reset_tol=0.002)
        orig = env.start_episode

        def start():
            state["ep"] += 1
            return orig()
        env.start_episode = start
        logs = []
        n = run_actor(env, root, max_episodes, max_lag=0, poll=0.01, log=logs.append)
        disc = [json.loads(l) for l in open(os.path.join(root, "discarded.jsonl"))] \
            if os.path.exists(os.path.join(root, "discarded.jsonl")) else []
        return root, n, disc, logs, protocol.read_stop(root)

    def test_operator_keep_discard_quit(self):
        import protocol

        C, R, Q = KEY_START, KEY_REPOSE, KEY_QUIT
        # ep0 runs -> r (discard ep0, re-pose) -> c (start ep1) -> c (keep ep1, start ep2) -> q (keep ep2, quit)
        root, n, disc, logs, stop = self._reviewed_run([C, R, C, C, Q], {(1, 3): KEY_LABEL})
        assert n == 2 and stop == 2 and len(disc) == 1, (n, stop, disc, logs)
        e0, e1 = protocol.read_episode(root, 0), protocol.read_episode(root, 1)
        assert e0["info_operator_success"].tolist() == [0, 0, 1, 1, 1], e0["info_operator_success"]  # ep1 kept
        assert not e1["info_operator_success"].any() and not os.path.exists(protocol.episode_path(root, 2))
        assert disc[0]["after_kept_episodes"] == 0 and disc[0]["steps"] == 5
        # q during an episode -> aborted; the final prompt keeps it with c (or q), or r then q discards it
        root, n, disc, logs, stop = self._reviewed_run([C, C], {(0, 3): KEY_QUIT})
        assert n == 1 and stop == 1 and not disc and str(protocol.read_episode(root, 0)["end_reason"]) == "aborted"
        root, n, disc, logs, stop = self._reviewed_run([C, R, Q], {(0, 3): KEY_QUIT})
        assert n == 0 and stop == 0 and len(disc) == 1 and disc[0]["end_reason"] == "aborted"
        # r during an episode: stopped and discarded at once, the session goes on (no quit needed)
        root, n, disc, logs, stop = self._reviewed_run([C, C, Q], {(0, 3): R})
        assert n == 1 and stop == 1 and len(disc) == 1, (n, stop, disc, logs)
        assert disc[0]["during_episode"] and disc[0]["steps"] == 3 and disc[0]["end_reason"] == "aborted", disc
        assert protocol.read_episode(root, 0)["action"].shape[0] == 5
        # q during the reset move after an episode: no crash, last prompt; c keeps it, r then q discards it
        for prompt, n_want, n_disc in (([C, C], 1, 0), ([C, R, Q], 0, 1)):
            root, n, disc, logs, stop = self._reviewed_run(prompt, {}, quit_in_move_after=0)
            assert n == n_want and stop == n_want and len(disc) == n_disc, (prompt, n, stop, disc, logs)
        # max_episodes reached: the last episode still waits for keep / discard
        root, n, disc, logs, stop = self._reviewed_run([C, C, C, C], {}, max_episodes=2)
        assert n == 2 and stop == 2 and not disc
        return ("r during an episode stops + discards it and the session continues; r at the prompt discards the held episode (never written, logged to discarded.jsonl), c keeps it and starts the "
                "next, q keeps it and writes STOP.json; q mid-episode -> aborted episode kept with c, discarded with "
                "r then q; the last episode before max_episodes is also reviewed")

    def test_policy_latency(self):
        if not self.a.published:
            return "SKIP (no --published policy)"
        import torch

        torch.set_num_threads(4)
        pol = torch.jit.load(self.a.published).eval()
        img = torch.randint(0, 256, (1, 6, 64, 64), dtype=torch.uint8)
        st = torch.randn(1, 19)
        with torch.no_grad():
            for _ in range(10):
                pol.act(img, st), pol.mean_and_std(img, st)
            ts = []
            for _ in range(100):
                t0 = time.perf_counter()
                pol.act(img, st)
                pol.mean_and_std(img, st)
                ts.append(time.perf_counter() - t0)
        ms = 1000 * np.array(ts)
        assert np.percentile(ms, 99) < 30, ms
        return f"act + mean_and_std on CPU (4 threads): median {np.median(ms):.1f} ms, p99 {np.percentile(ms, 99):.1f} ms"


def main() -> int:
    p = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    p.add_argument("--eval_dir", required=True)
    p.add_argument("--policy_spec", required=True)
    p.add_argument("--export_ts", default="")
    p.add_argument("--published", default="")
    p.add_argument("--export_live", default="")
    p.add_argument("--only", nargs="*")
    a = p.parse_args()
    import torch

    torch.set_num_threads(4)  # as the actor does; the robot PC's cores are shared
    t = Tests(a)
    names = [n for n in dir(t) if n.startswith("test_") and (not a.only or n in a.only)]
    fails = 0
    for n in names:
        t0 = time.time()
        try:
            msg = getattr(t, n)()
            print(f"PASS {n} ({time.time() - t0:.0f} s): {msg}", flush=True)
        except Exception:
            fails += 1
            print(f"FAIL {n}:\n{traceback.format_exc()}", flush=True)
    print(f"{len(names) - fails}/{len(names)} passed")
    return 1 if fails else 0


if __name__ == "__main__":
    sys.exit(main())
