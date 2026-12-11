# Copyright (c) 2024-2026, The UW Lab Project Developers. (https://github.com/uw-lab/UWLab/blob/main/CONTRIBUTORS.md).
# All Rights Reserved.
#
# SPDX-License-Identifier: BSD-3-Clause

"""FlashSAC vision RL tasks: side + wrist RGB cameras rendered by the UWLab Newton renderer (OptiX by default) plus a
non-privileged state. The ``policy`` group keeps the state expert's observation (expert envs), ``aux_state`` holds the
auxiliary state-prediction targets."""

from __future__ import annotations

import os
import torch
from pathlib import Path

import isaaclab.sim as sim_utils
from isaaclab.assets import AssetBaseCfg
from isaaclab.managers import CurriculumTermCfg as CurrTerm
from isaaclab.managers import EventTermCfg as EventTerm
from isaaclab.managers import ManagerTermBase
from isaaclab.managers import ObservationGroupCfg as ObsGroup
from isaaclab.managers import ObservationTermCfg as ObsTerm
from isaaclab.managers import SceneEntityCfg
from isaaclab.managers import TerminationTermCfg as DoneTerm
from isaaclab.sensors import CameraCfg
from isaaclab.utils import configclass
from isaaclab_tasks.utils import preset

from uwlab_assets import UWLAB_NEWTON_ASSETS_DIR
from uwlab_assets.robots.ur5e_robotiq_gripper import EXPLICIT_UR5E_ROBOTIQ_2F85
from uwlab_assets.robots.ur5e_robotiq_gripper.kinematics import ARM_JOINT_NAMES

from uwlab.utils.newton_warp_renderer_cfg import UWLabNewtonWarpRendererCfg

from ... import mdp as task_mdp
from ...mdp.visual_randomization import RandomizeVisuals
from .actions import Ur5eRobotiq2f85RelativeOSCEvalAction
from .data_collection_rgb_cfg import DataCollectionRGBObjectSceneCfg
from .rl_state_cfg import (
    POSE_OBS_CLIP,
    FinetuneEvalEventCfg,
    ObservationsCfg,
    RlStateSceneCfg,
    TrainEventCfg,
    Ur5eRobotiq2f85RelCartesianOSCTrainCfg,
    variants,
)

# the robot USD patched for the Newton renderer (HF branch newton); with the stock USD the inner fingers and
# pads are missing from the renders
VISION_ROBOT_USD = (
    f"{UWLAB_NEWTON_ASSETS_DIR}/Robots/UniversalRobots/Ur5e2f85RobotiqGripperCalibratedNewton/"
    "ur5e_robotiq_gripper_d415_mount_safety_calibrated.usd"
)
VISION_RES = 64
VISION_HORIZON = 160
DINO3_RES = 128
DINO3_MODEL_DIR = "/workspace/uwlab/checkpoints/dinov3"
TIMM_DIR = os.environ.get("UWLAB_TIMM_DIR", "/workspace/uwlab/_timm")
RESOURCES_DIR = Path(__file__).parent / "resources"

VISION_RENDERER = UWLabNewtonWarpRendererCfg(
    backend="optix",
    enable_patches=True,
    enable_textures=True,
    enable_shadows=False,
    enable_pbr=True,
    create_default_light=False,
    tone_mapper="aces",
    tone_blur=0.5,
    path_aa=4,
    path_samples=1,
    path_sky_clamp=5.0,
    path_sun=True,
)
"""One-bounce path lighting with OmniPBR materials and ACES tone mapping; ``RandomizeVisuals`` sets the dome, sky and
exposure. ``UWLAB_NEWTON_RENDER_BACKEND=warp`` selects the Warp BVH instead of OptiX."""


def _camera(prim_path: str, pos, rot, focal_length: float) -> CameraCfg:
    """A 64 px RGB camera at the real RealSense's fitted pose (ROS convention)."""
    return CameraCfg(
        prim_path=prim_path,
        update_period=0,
        update_latest_camera_pose=True,
        height=VISION_RES,
        width=VISION_RES,
        offset=CameraCfg.OffsetCfg(pos=pos, rot=rot, convention="ros"),
        data_types=["rgb"],
        spawn=sim_utils.PinholeCameraCfg(focal_length=focal_length),
    )


def _static_curtain(curtain) -> AssetBaseCfg:
    return AssetBaseCfg(
        prim_path=curtain.prim_path,
        init_state=AssetBaseCfg.InitialStateCfg(pos=curtain.init_state.pos, rot=curtain.init_state.rot),
        spawn=sim_utils.CuboidCfg(size=curtain.spawn.size, visual_material=curtain.spawn.visual_material),
    )


_RGB_SCENE = DataCollectionRGBObjectSceneCfg(num_envs=1)


@configclass
class VisionSceneCfg(RlStateSceneCfg):
    """The state task's scene plus the RGB data-collection curtains (static visuals) and the side + wrist cameras,
    fitted to the real ur5e RealSenses (2026-10-30: sim posed at recorded real joint angles, gripper silhouettes
    matched; side IoU 0.82-0.92, wrist 0.96). Focal lengths match square real crops centred on the principal points
    (side 476 px, wrist 460 px of the 640x480 colour streams). The side offset includes the reset states' mean
    robot-base offset (y -3.86 cm)."""

    curtain_left = _static_curtain(_RGB_SCENE.curtain_left)
    curtain_back = _static_curtain(_RGB_SCENE.curtain_back)
    curtain_right = _static_curtain(_RGB_SCENE.curtain_right)
    side_camera = _camera(
        "{ENV_REGEX_NS}/Robot/rgb_side_camera", (0.8263, 0.5318, 0.2900), (-0.32400, -0.77359, 0.50469, 0.20460), 27.053
    )
    wrist_camera = _camera(
        "{ENV_REGEX_NS}/Robot/robotiq_base_link/rgb_wrist_camera",
        (0.0320, -0.0062, -0.0583),
        (0.35130, 0.35514, 0.61136, 0.61376),
        28.03,
    )


def apply_isaac_rtx_settings_if_kit(env, env_ids, settings):
    from isaaclab.utils import has_kit

    if has_kit():
        task_mdp.apply_isaac_rtx_settings(env, env_ids, settings)


def stacked_rgb_image(env, sensor_cfgs: list[SceneEntityCfg]) -> torch.Tensor:
    """(N, 3 * n_cams, H, W) RGB in 0..255, channel-first."""
    return torch.cat(
        [env.scene.sensors[c.name].data.output["rgb"][..., :3].float() for c in sensor_cfgs], dim=-1
    ).permute(0, 3, 1, 2)


@configclass
class VisionImageObsCfg(ObsGroup):
    """Side and wrist RGB as one channel-first uint8-valued image, the FlashSAC-RGB pixel input."""

    image = ObsTerm(
        func=stacked_rgb_image, params={"sensor_cfgs": [SceneEntityCfg("side_camera"), SceneEntityCfg("wrist_camera")]}
    )

    def __post_init__(self):
        self.enable_corruption = False
        self.concatenate_terms = True


@configclass
class VisionStateObsCfg(ObsGroup):
    """Non-privileged state (no object poses): previous action, arm joint positions, end-effector pose (19-D)."""

    prev_actions = ObsTerm(func=task_mdp.last_action)
    joint_pos = ObsTerm(
        func=task_mdp.joint_pos,
        params={"asset_cfg": SceneEntityCfg("robot", joint_names=ARM_JOINT_NAMES, preserve_order=True)},
    )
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
class VisionAuxStateObsCfg(ObsGroup):
    """Auxiliary state-prediction targets (stored for the aux loss, never an actor / critic input): the insertive and
    receptive poses as the state expert sees them (wrist frame, axis-angle) and their position difference."""

    insertive_asset_pose = ObservationsCfg.PolicyCfg().insertive_asset_pose.replace()
    receptive_asset_pose = ObservationsCfg.PolicyCfg().receptive_asset_pose.replace()
    insertive_minus_receptive_position = ObsTerm(
        func=task_mdp.position_difference_in_frame,
        params={
            "target_asset_cfg": SceneEntityCfg("insertive_object"),
            "origin_asset_cfg": SceneEntityCfg("receptive_object"),
            "frame_cfg": SceneEntityCfg("robot", body_names="wrist_3_link"),
        },
        clip=POSE_OBS_CLIP,
    )

    def __post_init__(self):
        self.enable_corruption = False
        self.concatenate_terms = True


class dino_patch_tokens(ManagerTermBase):
    """Frozen DINO patch tokens (prefix tokens dropped), (N, n_cams * g * g, D), camera-major in ``sensor_cfgs`` order.
    ``model_path`` is a folder named after the timm pretrained tag (e.g. ``vit_small_patch16_dinov3.lvd1689m``)
    holding ``model.safetensors``. ``image_aug`` applies ``OmniResetImageAugV2`` (one draw per image) to the RGB
    before the encoder."""

    def __init__(self, cfg: ObsTerm, env):
        super().__init__(cfg, env)
        import sys

        path = cfg.params["model_path"]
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
        mean, std, dim = self.model.pretrained_cfg["mean"], self.model.pretrained_cfg["std"], self.model.num_features
        self.model = self.model.to(env.device).eval().requires_grad_(False)
        self.mean = torch.tensor(mean, device=env.device).view(1, 3, 1, 1)
        self.std = torch.tensor(std, device=env.device).view(1, 3, 1, 1)
        print(f"[dino] {path}: dim {dim}", flush=True)

        self.aug = None
        if cfg.params.get("image_aug", False):
            from uwlab_rl.flashsac.rgb import OmniResetImageAugV2

            self.aug = OmniResetImageAugV2(
                blur_kernel=cfg.params.get("blur_kernel", 3), blur_sigma=(0.1, cfg.params.get("blur_sigma_max", 0.6))
            )

    def _patch_tokens(self, x: torch.Tensor) -> torch.Tensor:
        """(B, g * g, D) patch tokens (prefix tokens dropped)."""
        h = self.model.forward_features(x).float()
        return h[:, self.model.num_prefix_tokens :]

    @torch.no_grad()
    def __call__(
        self,
        env,
        sensor_cfgs: list[SceneEntityCfg],
        model_path: str,
        chunk: int = 2048,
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
        out = [self._patch_tokens(x[i : i + chunk]) for i in range(0, x.shape[0], chunk)]
        return torch.cat(out, dim=0).unflatten(0, (-1, n_cams)).flatten(1, 2)


@configclass
class VisionDinoTokensObsCfg(ObsGroup):
    tokens = ObsTerm(
        func=dino_patch_tokens,
        params={
            "sensor_cfgs": [SceneEntityCfg("side_camera"), SceneEntityCfg("wrist_camera")],
            "model_path": f"{DINO3_MODEL_DIR}/vit_small_patch16_dinov3.lvd1689m",
        },
    )

    def __post_init__(self):
        self.enable_corruption = False
        self.concatenate_terms = True


@configclass
class VisionObservationsCfg(ObservationsCfg):
    vision_state: VisionStateObsCfg = VisionStateObsCfg()
    image: VisionImageObsCfg = VisionImageObsCfg()
    aux_state: VisionAuxStateObsCfg = VisionAuxStateObsCfg()
    dino_tokens: VisionDinoTokensObsCfg | None = None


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

        def u(lo_hi):
            return torch.empty(n, device=env.device).uniform_(*lo_hi)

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

            def t(a):
                return (a.torch if hasattr(a, "torch") else wp.to_torch(a)).clone()

            self._base = (t(pos), t(quat))
        env_ids = torch.arange(env.num_envs, device=env.device) if env_ids is None else env_ids.to(env.device)
        n = len(env_ids)

        def u(lo_hi):
            return torch.empty(n, device=env.device).uniform_(*lo_hi)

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
    """Interval redraw of the visual randomization: the ``visuals`` term (its reset call only draws an env once) and
    the camera jitter terms."""
    for name in term_names:
        term = env.event_manager.get_term_cfg(name)
        params = {**term.params, "redraw": True} if name == "visuals" else term.params
        term.func(env, env_ids, **params)


@configclass
class VisionEventCfg(TrainEventCfg):
    """The state task's events plus the visual randomization on reset and every 4 s: textures, HDRIs and lighting
    (``RandomizeVisuals``, the RGB data collection's lists and ranges) and the camera pose / focal-length jitter."""

    visuals = EventTerm(
        func=RandomizeVisuals,
        mode="reset",
        params={
            "randomize": True,
            "hdri_config_path": str(RESOURCES_DIR / "hdri_paths.yaml"),
            "texture_config_path": str(RESOURCES_DIR / "texture_paths.yaml"),
        },
    )
    randomize_side_camera = EventTerm(
        func=randomize_camera_world_pose,
        mode="reset",
        params={
            "sensor_name": "side_camera",
            "position_deltas": {"x": (-0.02, 0.02), "y": (-0.02, 0.02), "z": (-0.02, 0.02)},
            "euler_deltas": {"pitch": (-2.0, 2.0), "yaw": (-2.0, 2.0), "roll": (-2.0, 2.0)},
        },
    )
    randomize_wrist_camera = EventTerm(
        func=randomize_camera_local_pose,
        mode="reset",
        params={
            "sensor_name": "wrist_camera",
            "camera_frame": True,
            # +-3 mm (+-5 mm put the camera inside the D415 housing / mount); backward travel (+z) capped at 1 mm
            "position_deltas": {"x": (-0.003, 0.003), "y": (-0.003, 0.003), "z": (-0.003, 0.001)},
            "euler_deltas": {"pitch": (-2.0, 2.0), "yaw": (-2.0, 2.0), "roll": (-2.0, 2.0)},
        },
    )
    randomize_side_camera_focal_length = EventTerm(
        func=randomize_camera_focal_length_sensor,
        mode="reset",
        params={"sensor_name": "side_camera", "focal_length_range": (25.053, 29.053)},
    )
    randomize_wrist_camera_focal_length = EventTerm(
        func=randomize_camera_focal_length_sensor,
        mode="reset",
        params={"sensor_name": "wrist_camera", "focal_length_range": (27.03, 29.03)},
    )
    visual_rand_interval = EventTerm(
        func=_redraw_visuals,
        mode="interval",
        interval_range_s=(4.0, 4.0),
        params={"term_names": ["visuals", "randomize_side_camera", "randomize_wrist_camera"]},
    )


@configclass
class Ur5eRobotiq2f85RelCartesianOSCVisionFlashSACVisRandCfg(Ur5eRobotiq2f85RelCartesianOSCTrainCfg):
    """FlashSAC vision task: side + wrist RGB from the UWLab Newton renderer, visuals randomized (textures, HDRIs,
    lighting, camera pose and focal length) on reset and every 4 s (``VisionEventCfg``). Override the redraw with
    ``env.events.visual_rand_interval.interval_range_s=[T,T]`` (``[0,0]``: every step) or
    ``env.events.visual_rand_interval=null`` (reset only). Encoder: wide CNN on 64 px side + wrist RGB by default;
    ``presets=resnet_frozen|resnet|dino_map`` (see ``OmniReset_FlashSACVisionRunnerCfg``). Renders with OptiX
    (``UWLAB_NEWTON_RENDER_BACKEND=warp`` for the Warp BVH). Max sysid (explicit arm actuator, fixed full-range
    sysid / OSC-gain randomization), sparse success reward, (5 cm, 0.3 rad) pose-error clip, 160-step episodes.
    Assembly-neutral: pick the parts with ``env.scene.insertive_object`` / ``receptive_object`` and their reset
    datasets with ``env.events.reset_from_reset_states.params.dataset_dir``, as for ``...-State-v0``. Expert envs are
    off: enable with ``env.events.reset_from_reset_states.params.expert_env_every=<k>`` plus
    ``agent.algorithm.expert_policy_checkpoint=<ckpt>``."""

    scene: VisionSceneCfg = VisionSceneCfg(num_envs=1024, env_spacing=1.5)
    observations: VisionObservationsCfg = VisionObservationsCfg()
    events: VisionEventCfg = VisionEventCfg()
    actions: Ur5eRobotiq2f85RelativeOSCEvalAction = Ur5eRobotiq2f85RelativeOSCEvalAction()

    def __post_init__(self):
        super().__post_init__()
        self.sim.render_interval = self.decimation
        self.scene.insertive_object = variants["scene.insertive_object"]["peg"].replace()
        self.scene.receptive_object = variants["scene.receptive_object"]["peghole"].replace()
        self.scene.robot = EXPLICIT_UR5E_ROBOTIQ_2F85.replace(prim_path="{ENV_REGEX_NS}/Robot")
        self.scene.robot.spawn = self.scene.robot.spawn.replace(usd_path=VISION_ROBOT_USD)
        fixed = FinetuneEvalEventCfg()
        self.events.randomize_arm_sysid = fixed.randomize_arm_sysid
        self.events.randomize_osc_gains = fixed.randomize_osc_gains
        self.events.render_settings.func = apply_isaac_rtx_settings_if_kit
        # after super(): the state task's configure_isaac_rtx points every camera at RTX
        self.scene.side_camera.renderer_cfg = VISION_RENDERER
        self.scene.wrist_camera.renderer_cfg = VISION_RENDERER
        self.terminations.time_out = DoneTerm(func=task_mdp.time_out, time_out=True)
        self.episode_length_s = VISION_HORIZON * self.sim.dt * self.decimation
        self.num_rerenders_on_reset = 1
        self.rewards.ee_asset_distance = None
        self.rewards.dense_success_reward = None
        self.actions.arm.pose_error_clip = (0.05, 0.3)
        self.events.reset_from_reset_states.params["expert_env_every"] = 0
        self.curriculum.reset_event_log = CurrTerm(func=task_mdp.reset_event_log)
        # dino_map: frozen DINOv3 patch tokens at 128 px in place of the image (augmented here, before DINO)
        dino = VisionDinoTokensObsCfg()
        dino.tokens.params.update(image_aug=True, blur_kernel=5, blur_sigma_max=1.15)
        self.observations.dino_tokens = preset(default=None, dino_map=dino)
        self.observations.image = preset(default=self.observations.image, dino_map=None)
        for cam in (self.scene.side_camera, self.scene.wrist_camera):
            cam.height = preset(default=cam.height, dino_map=DINO3_RES)
            cam.width = preset(default=cam.width, dino_map=DINO3_RES)


@configclass
class Ur5eRobotiq2f85RelCartesianOSCVisionFlashSACNoVisRandCfg(Ur5eRobotiq2f85RelCartesianOSCVisionFlashSACVisRandCfg):
    """The FlashSAC vision task with fixed visuals: default sky and materials, no camera jitter."""

    def __post_init__(self):
        super().__post_init__()
        self.events.visuals.params = {"randomize": False}
        self.events.randomize_side_camera = None
        self.events.randomize_wrist_camera = None
        self.events.randomize_side_camera_focal_length = None
        self.events.randomize_wrist_camera_focal_length = None
        self.events.visual_rand_interval = None
