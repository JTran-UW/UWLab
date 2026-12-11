# Copyright (c) 2024-2026, The UW Lab Project Developers. (https://github.com/uw-lab/UWLab/blob/main/CONTRIBUTORS.md).
# All Rights Reserved.
#
# SPDX-License-Identifier: BSD-3-Clause

"""Vision RL task for the FlashSAC-RGB port: two 64x64 grayscale cameras plus a non-privileged state.

The ``policy`` group keeps the privileged state so the PPO state expert can drive expert-buffer collection;
the vision agent reads only ``camera`` and ``vision_state``. Terminations are removed: the vision wrapper owns
the fixed horizon so every env's episode stays synchronized (required by the episodic image replay buffer).
"""

from __future__ import annotations

import os
import torch

from isaaclab.managers import CurriculumTermCfg as CurrTerm
from isaaclab.managers import EventTermCfg as EventTerm
from isaaclab.managers import ManagerTermBase
from isaaclab.managers import ObservationGroupCfg as ObsGroup
from isaaclab.managers import ObservationTermCfg as ObsTerm
from isaaclab.managers import SceneEntityCfg
from isaaclab.managers import TerminationTermCfg as DoneTerm
from isaaclab.sensors import CameraCfg
from isaaclab.utils import configclass
from isaaclab_tasks.utils.presets import MultiBackendRendererCfg

from uwlab_assets.robots.ur5e_robotiq_gripper import EXPLICIT_UR5E_ROBOTIQ_2F85

from ... import mdp as task_mdp
from .actions import Ur5eRobotiq2f85RelativeOSCEvalAction
from .physics_presets import arm_joint_pos_obs, joint_pos_obs
from .rl_camera_bench_cfg import _RGB_SCENE, _camera, _static_curtain, apply_isaac_rtx_settings_if_kit, grayscale_image
from .rl_state_cfg import (
    POSE_OBS_CLIP,
    FinetuneEvalEventCfg,
    FinetuneEventCfg,
    ObservationsCfg,
    RlStateSceneCfg,
    Ur5eRobotiq2f85RelCartesianOSCTrainCfg,
    variants,
)
from .rl_state_symmetry_cfg import HOLE_SYMMETRY, PEG_SYMMETRY, SymmetryObsCfg

VISION_RES = 64
VISION_HORIZON = 160


@configclass
class VisionSceneCfg(RlStateSceneCfg):
    curtain_left = _static_curtain(_RGB_SCENE.curtain_left)
    curtain_back = _static_curtain(_RGB_SCENE.curtain_back)
    curtain_right = _static_curtain(_RGB_SCENE.curtain_right)
    front_camera = _camera(
        "{ENV_REGEX_NS}/Robot/rgb_front_camera",
        (1.0770121, -0.1679045, 0.4486344),
        (0.46613815, 0.25072644, 0.47107948, 0.70564552),
        13.20,
        res=VISION_RES,
    )
    wrist_camera = _camera(
        "{ENV_REGEX_NS}/Robot/robotiq_base_link/rgb_wrist_camera",
        (0.0182505, -0.00408447, -0.0689107),
        (-0.61819255, -0.6160212, 0.347879, 0.34254336),
        24.55,
        moving=True,
        res=VISION_RES,
    )


@configclass
class VisionImageObsCfg(ObsGroup):
    front = ObsTerm(func=grayscale_image, params={"sensor_cfg": SceneEntityCfg("front_camera")})
    wrist = ObsTerm(func=grayscale_image, params={"sensor_cfg": SceneEntityCfg("wrist_camera")})

    def __post_init__(self):
        self.enable_corruption = False
        self.concatenate_terms = False


@configclass
class VisionStateObsCfg(ObsGroup):
    """Non-privileged state (no object poses): 7 + 12 + 6 = 25-D."""

    prev_actions = ObsTerm(func=task_mdp.last_action)
    joint_pos = joint_pos_obs()
    end_effector_pose = ObsTerm(
        func=task_mdp.target_asset_pose_in_root_asset_frame,
        params={
            "target_asset_cfg": SceneEntityCfg("robot", body_names="wrist_3_link"),
            "root_asset_cfg": SceneEntityCfg("robot"),
            "rotation_repr": "axis_angle",
        },
        clip=POSE_OBS_CLIP,
    )

    def __post_init__(self):
        self.enable_corruption = False
        self.concatenate_terms = True


@configclass
class VisionObservationsCfg(ObservationsCfg):
    camera: VisionImageObsCfg = VisionImageObsCfg()
    vision_state: VisionStateObsCfg = VisionStateObsCfg()


@configclass
class Ur5eRobotiq2f85RelCartesianOSCVisionCfg(Ur5eRobotiq2f85RelCartesianOSCTrainCfg):
    scene: VisionSceneCfg = VisionSceneCfg(num_envs=1024, env_spacing=1.5)
    observations: VisionObservationsCfg = VisionObservationsCfg()

    def __post_init__(self):
        super().__post_init__()
        self.sim.render_interval = self.decimation
        self.scene.insertive_object = variants["scene.insertive_object"]["peg"].replace()
        self.scene.receptive_object = variants["scene.receptive_object"]["peghole"].replace()
        for name in ("front_camera", "wrist_camera"):
            cam = getattr(self.scene, name)
            cam.renderer_cfg = MultiBackendRendererCfg(isaacsim_rtx=cam.renderer_cfg)
        self.events.render_settings.func = apply_isaac_rtx_settings_if_kit
        # the vision wrapper resets all envs together every VISION_HORIZON steps
        self.terminations.time_out = None
        self.episode_length_s = 1.0e6
        self.events.reset_from_reset_states.params["max_states"] = None
        self.events.reset_from_reset_states.params["max_joint_vel"] = -1.0
        # symmetric success is opt-in (env.commands.task_command.symmetric_success=true)
        self.commands.task_command.insertive_symmetry = PEG_SYMMETRY
        self.commands.task_command.receptive_symmetry = HOLE_SYMMETRY


@configclass
class Vision3CamSceneCfg(VisionSceneCfg):
    side_camera = _camera(
        "{ENV_REGEX_NS}/Robot/rgb_side_camera",
        (0.8323904, 0.5877843, 0.2805111),
        (0.22122445, 0.51336143, 0.77676798, 0.29008842),
        20.10,
        res=VISION_RES,
    )


# Symmetry declarations of the jtran-uw main-branch assets the symmetry-invariant PPO expert was trained with.


# the symmetric state expert's policy obs, exactly as it was trained (State-Symmetry-v0)
SymExpertPolicyObsCfg = SymmetryObsCfg


@configclass
class VisionSymObservationsCfg(VisionObservationsCfg):
    policy: SymExpertPolicyObsCfg = SymExpertPolicyObsCfg()


@configclass
class Ur5eRobotiq2f85RelCartesianOSCVisionSymCfg(Ur5eRobotiq2f85RelCartesianOSCVisionCfg):
    """Vision task whose ``policy`` group is the symmetry-invariant expert observation (expert collection only)."""

    observations: VisionSymObservationsCfg = VisionSymObservationsCfg()


def stacked_gray_image(env, sensor_cfgs: list[SceneEntityCfg]) -> torch.Tensor:
    """(N, n_cams, H, W) grayscale in 0..255, rounded so uint8 replay storage is exact."""
    return torch.cat([grayscale_image(env, c) for c in sensor_cfgs], dim=-1).permute(0, 3, 1, 2).mul(255.0).round()


@configclass
class VisionStackedImageObsCfg(ObsGroup):
    """Front and wrist cameras as one channel-first image, the rsl_rl FlashSAC-RGB input."""

    image = ObsTerm(
        func=stacked_gray_image,
        params={"sensor_cfgs": [SceneEntityCfg("front_camera"), SceneEntityCfg("wrist_camera")]},
    )

    def __post_init__(self):
        self.enable_corruption = False
        self.concatenate_terms = True


@configclass
class VisionFlashSACObservationsCfg(VisionSymObservationsCfg):
    camera: VisionImageObsCfg | None = None
    image: VisionStackedImageObsCfg = VisionStackedImageObsCfg()


@configclass
class Ur5eRobotiq2f85RelCartesianOSCVisionFlashSACCfg(Ur5eRobotiq2f85RelCartesianOSCVisionSymCfg):
    """Vision task for rsl_rl FlashSAC-RGB: ``image`` + 25-D ``vision_state`` for the agent, the symmetric expert's
    ``policy`` obs for collection, and the env's own 160-step time-out (per-env resets, so frames re-render on reset).
    """

    observations: VisionFlashSACObservationsCfg = VisionFlashSACObservationsCfg()

    def __post_init__(self):
        super().__post_init__()
        self.terminations.time_out = DoneTerm(func=task_mdp.time_out, time_out=True)
        self.episode_length_s = VISION_HORIZON * self.sim.dt * self.decimation
        self.num_rerenders_on_reset = 1
        self.commands.task_command.symmetric_success = True


@configclass
class Ur5eRobotiq2f85RelCartesianOSCVisionFlashSACFinetuneCfg(Ur5eRobotiq2f85RelCartesianOSCVisionFlashSACCfg):
    """Sysid finetune of the pixel FlashSAC policy at the final Stage-2 setting from the start (no ADR / curriculum):
    explicit arm actuator, the eval OSC action (end-of-curriculum scales and gains), fixed full-range sysid + delay and
    OSC-gain randomization (``FinetuneEvalEventCfg`` terms), all four reset types."""

    actions: Ur5eRobotiq2f85RelativeOSCEvalAction = Ur5eRobotiq2f85RelativeOSCEvalAction()

    def __post_init__(self):
        super().__post_init__()
        apply_max_sysid(self)


def apply_max_sysid(cfg) -> None:
    """Final Stage-2 dynamics without a curriculum: explicit arm actuator + fixed full-range sysid/delay and OSC-gain
    randomization. Pair with the eval OSC action (``Ur5eRobotiq2f85RelativeOSCEvalAction``)."""
    cfg.scene.robot = EXPLICIT_UR5E_ROBOTIQ_2F85.replace(prim_path="{ENV_REGEX_NS}/Robot")
    fixed = FinetuneEvalEventCfg()
    cfg.events.randomize_arm_sysid = fixed.randomize_arm_sysid
    cfg.events.randomize_osc_gains = fixed.randomize_osc_gains


DINO_RES = 112
DINO3_RES = 128
DINO_MODEL_DIR = "/workspace/uwlab/checkpoints/dinov2"
DINO3_MODEL_DIR = "/workspace/uwlab/checkpoints/dinov3"
TIMM_DIR = os.environ.get("UWLAB_TIMM_DIR", "/workspace/uwlab/_timm")


class dino_features(ManagerTermBase):
    """Frozen DINO features per camera (RGB, normalized): a global token + a ``pool_grid`` x ``pool_grid`` average of
    the spatial features (0 = global only), concatenated over cameras.

    ``backend="hf"``: a transformers DINOv2 folder (global = CLS). ``backend="timm"``: a folder named after the timm
    pretrained tag (e.g. ``vit_small_patch16_dinov3.lvd1689m``) holding ``model.safetensors``; ViTs drop their prefix
    (CLS + register) tokens from the grid, ConvNeXts use the final feature map and its mean as the global token.
    """

    def __init__(self, cfg: ObsTerm, env):
        super().__init__(cfg, env)
        import os
        import sys

        path, self.backend = cfg.params["model_path"], cfg.params.get("backend", "hf")
        if self.backend == "hf":
            from transformers import Dinov2Model

            self.model = Dinov2Model.from_pretrained(path, torch_dtype=torch.bfloat16)
            mean, std, dim = (0.485, 0.456, 0.406), (0.229, 0.224, 0.225), self.model.config.hidden_size
        else:
            if os.path.isdir(TIMM_DIR) and TIMM_DIR not in sys.path:
                sys.path.insert(0, TIMM_DIR)
            import timm

            arch = os.path.basename(path.rstrip("/")).split(".")[0]
            self.model = timm.create_model(
                arch,
                pretrained=True,
                num_classes=0,
                pretrained_cfg_overlay=dict(file=os.path.join(path, "model.safetensors")),
            ).to(torch.bfloat16)
            mean, std, dim = (
                self.model.pretrained_cfg["mean"],
                self.model.pretrained_cfg["std"],
                self.model.num_features,
            )
        self.model = self.model.to(env.device).eval().requires_grad_(False)
        self.mean = torch.tensor(mean, device=env.device).view(1, 3, 1, 1)
        self.std = torch.tensor(std, device=env.device).view(1, 3, 1, 1)
        print(f"[dino] {path} ({self.backend}): dim {dim}, pool_grid {cfg.params['pool_grid']}", flush=True)

    def _global_and_grid(self, x: torch.Tensor) -> tuple[torch.Tensor, torch.Tensor]:
        """(B, D) global token and (B, D, g, g) spatial features."""
        if self.backend == "hf":
            h = self.model(pixel_values=x).last_hidden_state.float()
            g = x.shape[-1] // self.model.config.patch_size
            return h[:, 0], h[:, 1 : 1 + g * g].reshape(h.shape[0], g, g, -1).permute(0, 3, 1, 2)
        h = self.model.forward_features(x).float()
        if h.ndim == 4:
            return h.mean(dim=(2, 3)), h
        prefix = self.model.num_prefix_tokens
        g = int(round((h.shape[1] - prefix) ** 0.5))
        return h[:, 0], h[:, prefix:].reshape(h.shape[0], g, g, -1).permute(0, 3, 1, 2)

    @torch.no_grad()
    def __call__(
        self,
        env,
        sensor_cfgs: list[SceneEntityCfg],
        model_path: str,
        pool_grid: int,
        chunk: int = 2048,
        backend: str = "hf",
    ):
        feats = []
        for sensor_cfg in sensor_cfgs:
            rgb = env.scene.sensors[sensor_cfg.name].data.output["rgb"][..., :3].float().div(255.0).permute(0, 3, 1, 2)
            x = ((rgb - self.mean) / self.std).to(torch.bfloat16)
            out = []
            for i in range(0, x.shape[0], chunk):
                glob, grid = self._global_and_grid(x[i : i + chunk])
                parts = [glob]
                if pool_grid > 0:
                    parts.append(
                        torch.nn.functional.adaptive_avg_pool2d(grid, pool_grid).flatten(2).transpose(1, 2).flatten(1)
                    )
                out.append(torch.cat(parts, dim=-1))
            feats.append(torch.cat(out, dim=0))
        return torch.cat(feats, dim=-1)


class dino_patch_tokens(dino_features):
    """Frozen DINO patch tokens (prefix tokens dropped), (N, n_cams * g * g, D), camera-major in ``sensor_cfgs`` order.
    ``image_aug`` applies ``OmniResetImageAugV2`` (one draw per image) to the RGB before the encoder."""

    def __init__(self, cfg: ObsTerm, env):
        super().__init__(cfg, env)
        self.aug = None
        if cfg.params.get("image_aug", False):
            from uwlab_rl.flashsac.rgb import OmniResetImageAugV2

            self.aug = OmniResetImageAugV2(
                blur_kernel=cfg.params.get("blur_kernel", 3), blur_sigma=(0.1, cfg.params.get("blur_sigma_max", 0.6))
            )

    @torch.no_grad()
    def __call__(
        self,
        env,
        sensor_cfgs: list[SceneEntityCfg],
        model_path: str,
        pool_grid: int = 0,
        chunk: int = 2048,
        backend: str = "timm",
        image_aug: bool = False,
        blur_kernel: int = 3,
        blur_sigma_max: float = 0.6,
    ):
        n_cams = len(sensor_cfgs)
        rgb = torch.cat([env.scene.sensors[c.name].data.output["rgb"][..., :3] for c in sensor_cfgs], dim=-1)
        rgb = rgb.permute(0, 3, 1, 2).float()
        if self.aug is not None:
            rgb = self.aug(rgb).clamp(0.0, 255.0)
        x = rgb.div(255.0).unflatten(1, (n_cams, 3)).flatten(0, 1)
        x = ((x - self.mean) / self.std).to(torch.bfloat16)
        out = [
            self._global_and_grid(x[i : i + chunk])[1].flatten(2).transpose(1, 2) for i in range(0, x.shape[0], chunk)
        ]
        return torch.cat(out, dim=0).unflatten(0, (-1, n_cams)).flatten(1, 2)


class dino_block_tokens(dino_patch_tokens):
    """Frozen DINO tokens (prefix + patches) after the first ``split_block`` blocks, (N, n_cams * (P + g * g), D),
    camera-major: the cached input of the agent's ``dino_tail`` encoder. ``image_aug`` as ``dino_patch_tokens``."""

    @torch.no_grad()
    def __call__(
        self,
        env,
        sensor_cfgs: list[SceneEntityCfg],
        model_path: str,
        split_block: int = 10,
        pool_grid: int = 0,
        chunk: int = 2048,
        backend: str = "timm",
        image_aug: bool = False,
        blur_kernel: int = 3,
        blur_sigma_max: float = 0.6,
    ):
        from uwlab_rl.flashsac.rgb import dino_head_tokens

        n_cams = len(sensor_cfgs)
        rgb = torch.cat([env.scene.sensors[c.name].data.output["rgb"][..., :3] for c in sensor_cfgs], dim=-1)
        rgb = rgb.permute(0, 3, 1, 2).float()
        if self.aug is not None:
            rgb = self.aug(rgb).clamp(0.0, 255.0)
        x = rgb.div(255.0).unflatten(1, (n_cams, 3)).flatten(0, 1)
        x = ((x - self.mean) / self.std).to(torch.bfloat16)
        out = [dino_head_tokens(self.model, x[i : i + chunk], split_block).float() for i in range(0, x.shape[0], chunk)]
        return torch.cat(out, dim=0).unflatten(0, (-1, n_cams)).flatten(1, 2)


@configclass
class VisionDinoTokensObsCfg(ObsGroup):
    tokens = ObsTerm(
        func=dino_patch_tokens,
        params={
            "sensor_cfgs": [SceneEntityCfg("side_camera"), SceneEntityCfg("wrist_camera")],
            "model_path": f"{DINO3_MODEL_DIR}/vit_small_patch16_dinov3.lvd1689m",
            "backend": "timm",
            "pool_grid": 0,
        },
    )

    def __post_init__(self):
        self.enable_corruption = False
        self.concatenate_terms = True


@configclass
class VisionDinoObsCfg(ObsGroup):
    features = ObsTerm(
        func=dino_features,
        params={
            "sensor_cfgs": [SceneEntityCfg("front_camera"), SceneEntityCfg("wrist_camera")],
            "model_path": f"{DINO_MODEL_DIR}/small",
            "pool_grid": 2,
        },
    )

    def __post_init__(self):
        self.enable_corruption = False
        self.concatenate_terms = True


@configclass
class VisionDinoObservationsCfg(VisionSymObservationsCfg):
    camera: VisionImageObsCfg | None = None
    dino: VisionDinoObsCfg = VisionDinoObsCfg()


@configclass
class Ur5eRobotiq2f85RelCartesianOSCVisionDinoCfg(Ur5eRobotiq2f85RelCartesianOSCVisionFlashSACCfg):
    """Vision-FlashSAC with frozen DINOv2 features instead of pixels: RGB 112x112 front + wrist cameras -> ``dino``,
    plus ``vision_state`` with a 3-frame history (75-D)."""

    observations: VisionDinoObservationsCfg = VisionDinoObservationsCfg()

    def __post_init__(self):
        super().__post_init__()
        for cam in (self.scene.front_camera, self.scene.wrist_camera):
            cam.height = cam.width = DINO_RES
        for term in ("prev_actions", "joint_pos", "end_effector_pose"):
            getattr(self.observations.vision_state, term).history_length = 3


class randomize_camera_world_pose(ManagerTermBase):
    """Camera pose jitter through the sensor (``Camera.set_world_poses``), which every renderer sees: the USD-prim edit of
    ``randomize_tiled_cameras`` never reaches Newton Warp, whose static cameras render from the pose cached at startup.
    Deltas are applied to the startup world pose (positions in m, Euler angles in degrees)."""

    def __init__(self, cfg, env):
        super().__init__(cfg, env)
        self._base = None

    def __call__(self, env, env_ids, sensor_name, position_deltas, euler_deltas):
        import isaaclab.utils.math as math_utils

        cam = env.scene.sensors[sensor_name]
        if self._base is None:
            pos, quat = cam.data.pos_w, cam.data.quat_w_opengl
            self._base = (
                (pos.torch if hasattr(pos, "torch") else pos).clone(),
                (quat.torch if hasattr(quat, "torch") else quat).clone(),
            )
        env_ids = torch.arange(env.num_envs, device=env.device) if env_ids is None else env_ids.to(env.device)
        n = len(env_ids)
        u = lambda lo_hi: torch.empty(n, device=env.device).uniform_(*lo_hi)
        pos = self._base[0][env_ids] + torch.stack([u(position_deltas[k]) for k in ("x", "y", "z")], -1)
        rad = [torch.deg2rad(u(euler_deltas[k])) for k in ("roll", "pitch", "yaw")]
        quat = math_utils.quat_mul(math_utils.quat_from_euler_xyz(*rad), self._base[1][env_ids])
        cam.set_world_poses(pos, quat, env_ids=env_ids, convention="opengl")


class randomize_camera_local_pose(ManagerTermBase):
    """Camera mount (extrinsics) jitter on the sensor's parent-local offset, which an attached camera keeps as its link
    moves (Newton sites compose the body pose with the local offset every step). Deltas apply to the startup local pose:
    positions in m along the parent axes, or the camera's own axes (OpenGL: +x right, +y up, +z backward) when
    ``camera_frame``; Euler angles in degrees about the camera's own axes."""

    def __init__(self, cfg, env):
        super().__init__(cfg, env)
        self._base = None

    def __call__(self, env, env_ids, sensor_name, position_deltas, euler_deltas, camera_frame=False):
        import isaaclab.utils.math as math_utils
        import warp as wp

        cam = env.scene.sensors[sensor_name]
        view = cam._view
        if self._base is None:
            pos, quat = view.get_local_poses()
            t = lambda a: (a.torch if hasattr(a, "torch") else wp.to_torch(a)).clone()
            self._base = (t(pos), t(quat))
        env_ids = torch.arange(env.num_envs, device=env.device) if env_ids is None else env_ids.to(env.device)
        n = len(env_ids)
        u = lambda lo_hi: torch.empty(n, device=env.device).uniform_(*lo_hi)
        delta = torch.stack([u(position_deltas[k]) for k in ("x", "y", "z")], -1)
        if camera_frame:
            delta = math_utils.quat_apply(self._base[1][env_ids], delta)
        pos = self._base[0][env_ids] + delta
        rad = [torch.deg2rad(u(euler_deltas[k])) for k in ("roll", "pitch", "yaw")]
        quat = math_utils.quat_mul(self._base[1][env_ids], math_utils.quat_from_euler_xyz(*rad))
        idx = wp.from_torch(env_ids.to(torch.int32).contiguous())
        with view.xform_local_space_writer() as writer:
            writer.set_poses(
                wp.from_torch(pos.contiguous(), dtype=wp.vec3f), wp.from_torch(quat.contiguous(), dtype=wp.vec4f), idx
            )
        cam._update_poses(env_ids=idx, frame_op=0)


class offset_newton_visual_shapes(ManagerTermBase):
    """Shift visual-only Newton shapes (no collision) whose key contains ``pattern`` by ``dz`` (m) in their body frame,
    once at the first reset; render-only, physics untouched."""

    def __init__(self, cfg, env):
        super().__init__(cfg, env)
        self._done = False

    def __call__(self, env, env_ids, pattern, dz):
        if self._done:
            return
        import newton
        import warp as wp
        from isaaclab_newton.physics.newton_manager import NewtonManager

        model = NewtonManager.get_model()
        keys = list(getattr(model, "shape_key", None) or getattr(model, "shape_label"))
        flags = model.shape_flags.numpy()
        ids = [i for i, k in enumerate(keys) if pattern in str(k)]
        assert ids, f"no Newton shapes match {pattern!r}"
        assert not any(
            flags[i] & int(newton.ShapeFlags.COLLIDE_SHAPES) for i in ids
        ), f"{pattern!r} matches colliding shapes"
        wp.to_torch(model.shape_transform)[torch.tensor(ids, device=env.device), 2] += dz
        self._done = True


@configclass
class Ur5eRobotiq2f85RelCartesianOSCVisionDino3Cfg(Ur5eRobotiq2f85RelCartesianOSCVisionDinoCfg):
    """The DINO task with RGB 128x128 cameras and a timm DINOv3 backbone (ViT-S/16 by default; 8x8 patches)."""

    def __post_init__(self):
        super().__post_init__()
        for cam in (self.scene.front_camera, self.scene.wrist_camera):
            cam.height = cam.width = DINO3_RES
        self.observations.dino.features.params["backend"] = "timm"
        self.observations.dino.features.params["model_path"] = f"{DINO3_MODEL_DIR}/vit_small_patch16_dinov3.lvd1689m"


@configclass
class Ur5eRobotiq2f85RelCartesianOSCVisionDino3FinetuneCfg(Ur5eRobotiq2f85RelCartesianOSCVisionDino3Cfg):
    """The DINOv3 task at max sysid (see ``Ur5eRobotiq2f85RelCartesianOSCVisionFlashSACFinetuneCfg``)."""

    actions: Ur5eRobotiq2f85RelativeOSCEvalAction = Ur5eRobotiq2f85RelativeOSCEvalAction()

    def __post_init__(self):
        super().__post_init__()
        apply_max_sysid(self)


WRIST_SIDE = ("side_camera", "wrist_camera")
WRIST_SIDE_FRONT = ("front_camera", "side_camera", "wrist_camera")


def use_cameras(cfg, names: tuple[str, ...]) -> None:
    """Agent image / DINO input from ``names`` in order; the side camera matches the wrist camera's resolution and an
    unused front camera is removed (the front camera keeps its unzoomed 13.2 focal length)."""
    side = cfg.scene.side_camera
    side.height, side.width = cfg.scene.wrist_camera.height, cfg.scene.wrist_camera.width
    side.renderer_cfg = MultiBackendRendererCfg(isaacsim_rtx=side.renderer_cfg)
    if "front_camera" not in names:
        cfg.scene.front_camera = None
    term = cfg.observations.dino.features if getattr(cfg.observations, "dino", None) else cfg.observations.image.image
    term.params["sensor_cfgs"] = [SceneEntityCfg(n) for n in names]


@configclass
class Ur5eRobotiq2f85RelCartesianOSCVisionFlashSACWristSideCfg(Ur5eRobotiq2f85RelCartesianOSCVisionFlashSACCfg):
    """Pixel FlashSAC task on the side + wrist cameras (no front camera)."""

    scene: Vision3CamSceneCfg = Vision3CamSceneCfg(num_envs=1024, env_spacing=1.5)

    def __post_init__(self):
        super().__post_init__()
        use_cameras(self, WRIST_SIDE)


@configclass
class Ur5eRobotiq2f85RelCartesianOSCVisionFlashSACWristSideFrontCfg(Ur5eRobotiq2f85RelCartesianOSCVisionFlashSACCfg):
    """Pixel FlashSAC task on the unzoomed front + side + wrist cameras."""

    scene: Vision3CamSceneCfg = Vision3CamSceneCfg(num_envs=1024, env_spacing=1.5)

    def __post_init__(self):
        super().__post_init__()
        use_cameras(self, WRIST_SIDE_FRONT)


@configclass
class Ur5eRobotiq2f85RelCartesianOSCVisionDino3WristSideCfg(Ur5eRobotiq2f85RelCartesianOSCVisionDino3Cfg):
    """DINOv3 task on the side + wrist cameras (no front camera)."""

    scene: Vision3CamSceneCfg = Vision3CamSceneCfg(num_envs=1024, env_spacing=1.5)

    def __post_init__(self):
        super().__post_init__()
        use_cameras(self, WRIST_SIDE)


@configclass
class Ur5eRobotiq2f85RelCartesianOSCVisionDino3WristSideFrontCfg(Ur5eRobotiq2f85RelCartesianOSCVisionDino3Cfg):
    """DINOv3 task on the unzoomed front + side + wrist cameras."""

    scene: Vision3CamSceneCfg = Vision3CamSceneCfg(num_envs=1024, env_spacing=1.5)

    def __post_init__(self):
        super().__post_init__()
        use_cameras(self, WRIST_SIDE_FRONT)


@configclass
class Ur5eRobotiq2f85RelCartesianOSCVisionFlashSACWristSideSysidCfg(
    Ur5eRobotiq2f85RelCartesianOSCVisionFlashSACWristSideCfg
):
    """Pixel side + wrist task at max sysid (see ``Ur5eRobotiq2f85RelCartesianOSCVisionFlashSACFinetuneCfg``)."""

    actions: Ur5eRobotiq2f85RelativeOSCEvalAction = Ur5eRobotiq2f85RelativeOSCEvalAction()

    def __post_init__(self):
        super().__post_init__()
        apply_max_sysid(self)


def stacked_rgb_image(env, sensor_cfgs: list[SceneEntityCfg]) -> torch.Tensor:
    """(N, 3 * n_cams, H, W) RGB in 0..255, the colour counterpart of ``stacked_gray_image``."""
    return torch.cat(
        [env.scene.sensors[c.name].data.output["rgb"][..., :3].float() for c in sensor_cfgs], dim=-1
    ).permute(0, 3, 1, 2)


_SYM_OBS = SymmetryObsCfg()


@configclass
class VisionAuxStateObsCfg(ObsGroup):
    """Auxiliary state-prediction targets (stored for the aux loss, never an actor / critic input): peg and hole poses
    and the peg-minus-hole position, exactly as the symmetry expert sees them (wrist frame, symmetry-reduced)."""

    insertive_asset_pose = _SYM_OBS.insertive_asset_pose.replace()
    receptive_asset_pose = _SYM_OBS.receptive_asset_pose.replace()
    insertive_minus_receptive_position = _SYM_OBS.insertive_minus_receptive_position.replace()

    def __post_init__(self):
        self.enable_corruption = False
        self.concatenate_terms = True


@configclass
class VisionFlashSACAuxObservationsCfg(VisionFlashSACObservationsCfg):
    aux_state: VisionAuxStateObsCfg = VisionAuxStateObsCfg()


@configclass
class Ur5eRobotiq2f85RelCartesianOSCVisionFlashSACWristSideSysidRGBCfg(
    Ur5eRobotiq2f85RelCartesianOSCVisionFlashSACWristSideSysidCfg
):
    """The side + wrist max-sysid pixel task with RGB instead of grayscale cameras (6 image channels)."""

    def __post_init__(self):
        super().__post_init__()
        self.observations.image.image.func = stacked_rgb_image


@configclass
class Ur5eRobotiq2f85RelCartesianOSCVisionFlashSACWristSideSysidAuxCfg(
    Ur5eRobotiq2f85RelCartesianOSCVisionFlashSACWristSideSysidCfg
):
    """The side + wrist max-sysid pixel task plus the ``aux_state`` group for the auxiliary state-prediction loss."""

    observations: VisionFlashSACAuxObservationsCfg = VisionFlashSACAuxObservationsCfg()


@configclass
class Ur5eRobotiq2f85RelCartesianOSCVisionFlashSACWristSideSysidAuxRGBCfg(
    Ur5eRobotiq2f85RelCartesianOSCVisionFlashSACWristSideSysidAuxCfg
):
    """The side + wrist max-sysid aux task with RGB instead of grayscale cameras (6 image channels)."""

    def __post_init__(self):
        super().__post_init__()
        self.observations.image.image.func = stacked_rgb_image


def apply_real_camera_calibration(cfg) -> None:
    """Side + wrist cameras fitted to the real ur5e RealSenses (2026-10-30: sim posed at recorded real joint angles, gripper
    silhouettes matched; side IoU 0.82-0.92, wrist 0.96). Focal lengths match square real crops centred on the principal
    points (side 476 px, wrist 460 px of the 640x480 colour streams: no edge padding). Side offset includes the reset states'
    mean robot-base offset (y -3.86 cm); jitter is narrowed around the calibrated poses."""
    cfg.scene.side_camera.offset = CameraCfg.OffsetCfg(
        pos=(0.8263, 0.5318, 0.2900), rot=(-0.32400, -0.77359, 0.50469, 0.20460), convention="ros"
    )
    cfg.scene.side_camera.spawn.focal_length = 27.053
    cfg.scene.wrist_camera.offset = CameraCfg.OffsetCfg(
        pos=(0.0320, -0.0062, -0.0583), rot=(0.35130, 0.35514, 0.61136, 0.61376), convention="ros"
    )
    cfg.scene.wrist_camera.spawn.focal_length = 28.03
    cfg.events.randomize_side_camera.params.update(
        position_deltas={"x": (-0.02, 0.02), "y": (-0.02, 0.02), "z": (-0.02, 0.02)},
        euler_deltas={"pitch": (-2.0, 2.0), "yaw": (-2.0, 2.0), "roll": (-2.0, 2.0)},
    )
    cfg.events.randomize_wrist_camera.params.update(
        # ±3 mm (±5 mm put the camera inside the D415 housing / mount: black or occluded wrist frames); camera-frame
        # backward travel (+z) is the risky direction, so it is capped at 1 mm
        position_deltas={"x": (-0.003, 0.003), "y": (-0.003, 0.003), "z": (-0.003, 0.001)},
        euler_deltas={"pitch": (-2.0, 2.0), "yaw": (-2.0, 2.0), "roll": (-2.0, 2.0)},
    )


class randomize_camera_focal_length_sensor(ManagerTermBase):
    """Focal-length jitter on the sensor's intrinsic matrices, which the Newton renderer reads per world every frame
    (the USD-attribute edit of ``randomize_camera_focal_length`` only reaches RTX)."""

    def __init__(self, cfg, env):
        super().__init__(cfg, env)
        self._base = None

    def __call__(self, env, env_ids, sensor_name, focal_length_range):
        import warp as wp

        cam = env.scene.sensors[sensor_name]
        k = wp.to_torch(cam.data.intrinsic_matrices.warp)
        if self._base is None:
            self._base = (k[:, 0, 0].clone(), k[:, 1, 1].clone(), float(cam.cfg.spawn.focal_length))
        env_ids = torch.arange(env.num_envs, device=env.device) if env_ids is None else env_ids.to(env.device)
        scale = torch.empty(len(env_ids), device=env.device).uniform_(*focal_length_range) / self._base[2]
        k[env_ids, 0, 0] = self._base[0][env_ids] * scale
        k[env_ids, 1, 1] = self._base[1][env_ids] * scale


def _redraw_visuals(env, env_ids, term_names: list[str]) -> None:
    """Interval redraw of the visual randomization: the ``rtx_look`` term (its reset call only draws an env once) and
    the camera jitter terms."""
    for name in term_names:
        term = env.event_manager.get_term_cfg(name)
        params = {**term.params, "redraw": True} if name == "rtx_look" else term.params
        term.func(env, env_ids, **params)


RTX_LOOK_EVENTS = (
    "rtx_look",
    "lower_table_mat",
    "randomize_side_camera",
    "randomize_wrist_camera",
    "randomize_side_camera_focal_length",
    "randomize_wrist_camera_focal_length",
    "visual_rand_interval",
)


# The OmniReset RGB collection's lighting as it renders in RTX: the UR5e USD's per-env white dome lights dominate and the
# HDRI sky light has no measurable effect (11-23: side brightness 90.7-90.9 over 12 HDRIs / intensities / orientations).
# The twin match: a white dome of 8.5 (RTX dome / 1000 units) and no sky contribution, ACES at +0.45 stops.
# matched to OmniReset rgb0 brightness quantiles: white ambient 0.5 + randomly oriented sky with shadow-casting suns
OR_LIGHTING = {"dome": 0.5, "sky_random_orientation": True}
OR_LIGHTING_RENDER = {"path_samples": 1, "path_sky_clamp": 5.0, "path_sun": True}


def add_rtx_look(cfg, randomize: bool = False, interval_s: float | None = None, or_lighting: bool = False) -> None:
    """The look of the RTX RealCam GlobalDome7k tasks on the UWLab Newton renderer, which also runs on GPUs without
    RTX: one-bounce path lighting under a white dome (7000) plus the sky map (1000), OmniPBR materials, ACES at
    +0.45 stops, and the real-fitted side + wrist cameras. ``randomize`` adds the RTX randomization
    (``mdp.rtx_look.RandomizeRtxLook``: the same textures, HDRIs and ranges) and the camera pose / focal jitter, on
    reset and every ``interval_s`` (one ``visual_rand_interval`` event). Replaces any look set by an earlier call."""
    from pathlib import Path

    from uwlab.utils.newton_warp_renderer_cfg import UWLabNewtonWarpRendererCfg

    from ...mdp.rtx_look import RandomizeRtxLook

    for name in RTX_LOOK_EVENTS:
        setattr(cfg.events, name, None)
    for name in ("side_camera", "wrist_camera"):
        camera = getattr(cfg.scene, name)
        camera.renderer_cfg = UWLabNewtonWarpRendererCfg(
            enable_patches=True,
            enable_textures=True,
            enable_shadows=False,
            enable_pbr=True,
            create_default_light=False,
            tone_mapper="aces",
            tone_blur=0.5,
            path_aa=4,
            **{"path_samples": 1, "path_sky_clamp": 5.0, **(OR_LIGHTING_RENDER if or_lighting else {})},
        )
        camera.update_latest_camera_pose = True
    params: dict = {"randomize": randomize, "redraw_on_reset": False, **(OR_LIGHTING if or_lighting else {})}
    if randomize:
        res = Path(__file__).parent / "resources"
        params.update(
            hdri_config_path=str(res / "hdri_paths_train_subset100.yaml"),
            texture_config_path=str(res / "texture_paths_train_subset150.yaml"),
        )
    cfg.events.rtx_look = EventTerm(func=RandomizeRtxLook, mode="reset", params=params)
    # objects rest ~3 mm below the visual mat top under Newton; without this the mat shows through the hole floor
    cfg.events.lower_table_mat = EventTerm(
        func=offset_newton_visual_shapes, mode="reset", params={"pattern": "/Table/visuals/vention_mat", "dz": -0.003}
    )
    cfg.events.randomize_side_camera = EventTerm(
        func=randomize_camera_world_pose,
        mode="reset",
        params={"sensor_name": "side_camera", "position_deltas": {}, "euler_deltas": {}},
    )
    cfg.events.randomize_wrist_camera = EventTerm(
        func=randomize_camera_local_pose,
        mode="reset",
        params={"sensor_name": "wrist_camera", "camera_frame": True, "position_deltas": {}, "euler_deltas": {}},
    )
    apply_real_camera_calibration(cfg)
    if not randomize:
        cfg.events.randomize_side_camera = None
        cfg.events.randomize_wrist_camera = None
        return
    # the RealCam task's focal ranges, about the calibrated focal lengths
    cfg.events.randomize_side_camera_focal_length = EventTerm(
        func=randomize_camera_focal_length_sensor,
        mode="reset",
        params={"sensor_name": "side_camera", "focal_length_range": (25.053, 29.053)},
    )
    cfg.events.randomize_wrist_camera_focal_length = EventTerm(
        func=randomize_camera_focal_length_sensor,
        mode="reset",
        params={"sensor_name": "wrist_camera", "focal_length_range": (27.03, 29.03)},
    )
    if interval_s is not None:
        cfg.events.visual_rand_interval = EventTerm(
            func=_redraw_visuals,
            mode="interval",
            interval_range_s=(interval_s, interval_s),
            params={"term_names": ["rtx_look", "randomize_side_camera", "randomize_wrist_camera"]},
        )


@configclass
class Ur5eRobotiq2f85RelCartesianOSCVisionFlashSACWristSideSysidAuxRGBRtxLookArmJointsVisRand4sCfg(
    Ur5eRobotiq2f85RelCartesianOSCVisionFlashSACWristSideSysidAuxRGBCfg
):
    """The Newton-renderer twin of the RTX ``VisRand-ArmJoints-RealCam-...-GlobalDome7k`` tasks: the RTX look with
    its appearance, sky and camera randomization redrawn on reset and every 4 s."""

    def __post_init__(self):
        super().__post_init__()
        self.observations.vision_state.joint_pos = arm_joint_pos_obs()
        add_rtx_look(self, randomize=True, interval_s=4.0)


@configclass
class Ur5eRobotiq2f85RelCartesianOSCVisionFlashSACWristSideSysidAuxRGBRtxLookArmJointsVisRand4sExpertEnvsCfg(
    Ur5eRobotiq2f85RelCartesianOSCVisionFlashSACWristSideSysidAuxRGBRtxLookArmJointsVisRand4sCfg
):
    """The RtxLook VisRand4s twin where every 20th env (5%) executes the state expert (train with
    ``agent.algorithm.expert_policy_checkpoint=<ckpt>``): the twin of ``...RealCam-ExpertEnvs-GlobalDome7k-NoDLAA``."""

    def __post_init__(self):
        super().__post_init__()
        self.events.reset_from_reset_states.params["expert_env_every"] = 20
        self.curriculum.reset_event_log = CurrTerm(func=task_mdp.reset_event_log)


@configclass
class Ur5eRobotiq2f85RelCartesianOSCVisionFlashSACWristSideSysidAuxRGBRtxLookArmJointsVisRand4sExpertEnvsDino3MAPCfg(
    Ur5eRobotiq2f85RelCartesianOSCVisionFlashSACWristSideSysidAuxRGBRtxLookArmJointsVisRand4sExpertEnvsCfg
):
    """The expert-envs twin with frozen DINOv3 ViT-S/16 patch tokens (``dino_tokens``, 2 x 64 x 384 at 128 px side + wrist) in
    place of the image, for the map encoder. Image augmentation runs here, before DINO (eval: set
    ``env.observations.dino_tokens.tokens.params.image_aug=false``)."""

    def __post_init__(self):
        super().__post_init__()
        for cam in (self.scene.side_camera, self.scene.wrist_camera):
            cam.height = cam.width = DINO3_RES
        self.observations.dino_tokens = VisionDinoTokensObsCfg()
        self.observations.dino_tokens.tokens.params.update(
            sensor_cfgs=list(self.observations.image.image.params["sensor_cfgs"]),
            image_aug=True,
            blur_kernel=5,
            blur_sigma_max=1.15,
        )
        self.observations.image = None


@configclass
class Ur5eRobotiq2f85RelCartesianOSCVisionFlashSACWristSideSysidAuxRGBRtxLookArmJointsVisRand4sExpertEnvsDino3TailCfg(
    Ur5eRobotiq2f85RelCartesianOSCVisionFlashSACWristSideSysidAuxRGBRtxLookArmJointsVisRand4sExpertEnvsDino3MAPCfg
):
    """The Dino3MAP twin with DINOv3 tokens after block 10 (prefix + patches, 2 x 69 x 384) for the ``dino_tail``
    encoder, which trains the last 2 blocks."""

    def __post_init__(self):
        super().__post_init__()
        self.observations.dino_tokens.tokens.func = dino_block_tokens
        self.observations.dino_tokens.tokens.params["split_block"] = 10


@configclass
class Ur5eRobotiq2f85RelCartesianOSCVisionFlashSACVisRandCfg(
    Ur5eRobotiq2f85RelCartesianOSCVisionFlashSACWristSideSysidAuxRGBRtxLookArmJointsVisRand4sExpertEnvsDino3TailCfg
):
    """FlashSAC vision task: RtxLook + ORLight on the UWLab renderer (Warp / OptiX), randomized (textures, HDRIs,
    lighting, camera pose and focal length) on reset and every 4 s. Override the redraw with
    ``env.events.visual_rand_interval.interval_range_s=[T,T]`` (``[0,0]``: every step) or
    ``env.events.visual_rand_interval=null`` (reset only)."""

    def __post_init__(self):
        super().__post_init__()
        add_rtx_look(self, randomize=True, interval_s=4.0, or_lighting=True)


@configclass
class Ur5eRobotiq2f85RelCartesianOSCVisionFlashSACNoVisRandCfg(Ur5eRobotiq2f85RelCartesianOSCVisionFlashSACVisRandCfg):
    """The FlashSAC vision task with the RtxLook + ORLight look and no visual randomization."""

    def __post_init__(self):
        super().__post_init__()
        add_rtx_look(self, randomize=False, or_lighting=True)


@configclass
class Ur5eRobotiq2f85RelCartesianOSCVisionFlashSACWristSideSysidAuxRGBRtxLookArmJointsVisRand4sExpertEnvsORLightCfg(
    Ur5eRobotiq2f85RelCartesianOSCVisionFlashSACWristSideSysidAuxRGBRtxLookArmJointsVisRand4sExpertEnvsCfg
):
    """The image-observation task under the OmniReset-matched lighting (``OR_LIGHTING``)."""

    def __post_init__(self):
        super().__post_init__()
        self.events.rtx_look.params.update(OR_LIGHTING)
        for cam in (self.scene.side_camera, self.scene.wrist_camera):
            cam.renderer_cfg = cam.renderer_cfg.replace(**OR_LIGHTING_RENDER)


def _pose_term(target: SceneEntityCfg, root: SceneEntityCfg, rotation_repr: str) -> ObsTerm:
    return ObsTerm(
        func=task_mdp.target_asset_pose_in_root_asset_frame,
        params={"target_asset_cfg": target, "root_asset_cfg": root, "rotation_repr": rotation_repr},
    )


@configclass
class HasTeacherPolicyObsCfg(ObsGroup):
    """The 395-d ``policy`` group of yandaboa's HasTeacher state teachers (5-frame history, term-major, no noise):
    the standard state-expert terms with both peg poses in the ``square_peg`` encoding; never an actor/critic input."""

    insertive_asset_in_receptive_asset_frame = _pose_term(
        SceneEntityCfg("insertive_object"), SceneEntityCfg("receptive_object"), "square_peg"
    )
    prev_actions = ObsTerm(func=task_mdp.last_action)
    joint_pos = ObsTerm(func=task_mdp.joint_pos)
    end_effector_pose = _pose_term(
        SceneEntityCfg("robot", body_names="wrist_3_link"), SceneEntityCfg("robot"), "axis_angle"
    )
    insertive_asset_pose = _pose_term(
        SceneEntityCfg("insertive_object"), SceneEntityCfg("robot", body_names="wrist_3_link"), "square_peg"
    )
    receptive_asset_pose = _pose_term(
        SceneEntityCfg("receptive_object"), SceneEntityCfg("robot", body_names="wrist_3_link"), "axis_angle"
    )

    def __post_init__(self):
        self.enable_corruption = False
        self.concatenate_terms = True
        self.history_length = 5


@configclass
class Ur5eRobotiq2f85RelCartesianOSCVisionFlashSACWristSideSysidAuxRGBRtxLookArmJointsVisRand4sExpertEnvsORLightHasTeacherCfg(
    Ur5eRobotiq2f85RelCartesianOSCVisionFlashSACWristSideSysidAuxRGBRtxLookArmJointsVisRand4sExpertEnvsORLightCfg
):
    """The raw-image ORLight task plus the ``teacher`` obs group of yandaboa's multimodal HasTeacher BC teacher."""

    def __post_init__(self):
        super().__post_init__()
        self.observations.teacher = HasTeacherPolicyObsCfg()


@configclass
class Ur5eRobotiq2f85RelCartesianOSCVisionRoundTrunkCfg(Ur5eRobotiq2f85RelCartesianOSCVisionFlashSACVisRandCfg):
    """Dino3Tail-ORLight on FurnitureBench round-table trunk (round leg into the table top), matched to its PhysX state
    expert (``State-Finetune-v0`` with sysid / OSC-gain randomization and the action scale frozen at full progress):
    43-D expert obs, 1.0 rad pose-error clip, 32 s episodes, 5-frame ``vision_state``. Run on PhysX (no Newton preset).
    """

    def __post_init__(self):
        super().__post_init__()
        from uwlab_assets import UWLAB_JTRAN_ASSETS_DIR

        self.scene.insertive_object = variants["scene.insertive_object"]["fbroundleg"].replace()
        self.scene.receptive_object = variants["scene.receptive_object"]["fbroundtop"].replace()
        self.commands.task_command.insertive_symmetry = None
        self.commands.task_command.receptive_symmetry = None
        for name in ("insertive_asset_pose", "receptive_asset_pose"):
            getattr(self.observations.aux_state, name).params["symmetry"] = None
        from uwlab_assets.robots.ur5e_robotiq_gripper.kinematics import ARM_JOINT_NAMES

        self.observations.policy = ObservationsCfg.PolicyCfg()
        self.observations.vision_state.joint_pos = ObsTerm(  # PhysX-only task: the plain term, not the physics preset
            func=task_mdp.joint_pos,
            params={"asset_cfg": SceneEntityCfg("robot", joint_names=ARM_JOINT_NAMES, preserve_order=True)},
        )
        for name in ("prev_actions", "joint_pos", "end_effector_pose"):
            getattr(self.observations.vision_state, name).history_length = 5
        ft = FinetuneEventCfg()
        for name in ("randomize_arm_sysid", "randomize_osc_gains"):
            term = getattr(ft, name)
            term.params["initial_scale_progress"] = 1.0
            setattr(self.events, name, term)
        self.actions.arm.scale_xyz_axisangle = (0.01, 0.01, 0.002, 0.02, 0.02, 0.2)
        self.actions.arm.pose_error_clip = (0.05, 1.0)
        reset = self.events.reset_from_reset_states.params
        reset["dataset_dir"] = f"{UWLAB_JTRAN_ASSETS_DIR}/Datasets/OmniReset"
        reset["probs"] = [1.0, 1.0, 1.0, 1.0]
        self.rewards.ee_asset_distance = None
        self.rewards.dense_success_reward = None
        self.episode_length_s = 32.0
        self.events.lower_table_mat = None  # Newton-contact offset; PhysX rests objects on the mat
