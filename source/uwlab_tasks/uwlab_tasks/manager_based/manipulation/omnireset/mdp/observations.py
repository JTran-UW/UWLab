# Copyright (c) 2024-2026, The UW Lab Project Developers. (https://github.com/uw-lab/UWLab/blob/main/CONTRIBUTORS.md).
# All Rights Reserved.
#
# SPDX-License-Identifier: BSD-3-Clause

import torch
import torch.nn.functional as F

import isaaclab.utils.math as math_utils
import warp as wp
from isaaclab.assets import Articulation, RigidObject
from isaaclab.envs import ManagerBasedEnv, ManagerBasedRLEnv
from isaaclab.managers import ManagerTermBase, ObservationTermCfg, SceneEntityCfg
from isaaclab.sensors import Camera, RayCasterCamera, TiledCamera

from uwlab_tasks.manager_based.manipulation.omnireset.assembly_keypoints import Offset
from uwlab_tasks.manager_based.manipulation.omnireset.mdp import utils


def target_asset_pose_in_root_asset_frame(
    env: ManagerBasedEnv,
    target_asset_cfg: SceneEntityCfg,
    root_asset_cfg: SceneEntityCfg = SceneEntityCfg("robot"),
    target_asset_offset=None,
    root_asset_offset=None,
    rotation_repr: str = "quat",
):
    target_asset: RigidObject | Articulation = env.scene[target_asset_cfg.name]
    root_asset: RigidObject | Articulation = env.scene[root_asset_cfg.name]

    target_body_idx = 0 if isinstance(target_asset_cfg.body_ids, slice) else target_asset_cfg.body_ids
    root_body_idx = 0 if isinstance(root_asset_cfg.body_ids, slice) else root_asset_cfg.body_ids

    target_pos = target_asset.data.body_link_pos_w.torch[:, target_body_idx].view(-1, 3)
    target_quat = target_asset.data.body_link_quat_w.torch[:, target_body_idx].view(-1, 4)
    root_pos = root_asset.data.body_link_pos_w.torch[:, root_body_idx].view(-1, 3)
    root_quat = root_asset.data.body_link_quat_w.torch[:, root_body_idx].view(-1, 4)

    if root_asset_offset is not None:
        root_pos, root_quat = root_asset_offset.combine(root_pos, root_quat)
    if target_asset_offset is not None:
        target_pos, target_quat = target_asset_offset.combine(target_pos, target_quat)

    target_pos_b, target_quat_b = math_utils.subtract_frame_transforms(root_pos, root_quat, target_pos, target_quat)

    if rotation_repr == "axis_angle":
        axis_angle = math_utils.axis_angle_from_quat(target_quat_b)
        return torch.cat([target_pos_b, axis_angle], dim=1)
    elif rotation_repr == "quat":
        return torch.cat([target_pos_b, target_quat_b], dim=1)
    elif rotation_repr == "square_peg":
        # yandaboa/UWLab-patrick-private encode_pose: even tensors of the axes, invariant to a square prism's 8 symmetries
        rot = math_utils.matrix_from_quat(target_quat_b)
        x, y, z = rot[..., 0], rot[..., 1], rot[..., 2]
        idx2 = torch.combinations(torch.arange(3, device=rot.device), r=2, with_replacement=True)
        idx4 = torch.combinations(torch.arange(3, device=rot.device), r=4, with_replacement=True)
        axis_line = z[:, idx2].prod(dim=-1)
        cross_section = x[:, idx4].prod(dim=-1) + y[:, idx4].prod(dim=-1)
        return torch.cat([target_pos_b, axis_line, cross_section], dim=1)
    else:
        raise ValueError(f"Invalid rotation_repr: {rotation_repr}. Must be one of: 'quat', 'axis_angle'")


class target_asset_pose_in_root_asset_frame_with_metadata(ManagerTermBase):
    """Get target asset pose in root asset frame with offsets automatically read from metadata.

    This is similar to target_asset_pose_in_root_asset_frame but automatically reads the
    assembled offsets from the asset USD metadata instead of requiring manual specification.
    """

    def __init__(self, cfg: ObservationTermCfg, env: ManagerBasedEnv):
        super().__init__(cfg, env)

        target_asset_cfg: SceneEntityCfg = cfg.params.get("target_asset_cfg")
        root_asset_cfg: SceneEntityCfg = cfg.params.get("root_asset_cfg", SceneEntityCfg("robot"))
        target_asset_offset_metadata_key: str = cfg.params.get("target_asset_offset_metadata_key")
        root_asset_offset_metadata_key: str = cfg.params.get("root_asset_offset_metadata_key")

        self.target_asset: RigidObject | Articulation = env.scene[target_asset_cfg.name]
        self.root_asset: RigidObject | Articulation = env.scene[root_asset_cfg.name]
        self.target_asset_cfg = target_asset_cfg
        self.root_asset_cfg = root_asset_cfg
        self.rotation_repr = cfg.params.get("rotation_repr", "quat")

        # Read root asset offset from metadata
        if root_asset_offset_metadata_key is not None:
            root_usd_path = self.root_asset.cfg.spawn.usd_path
            root_metadata = utils.read_metadata_from_usd_directory(root_usd_path)
            root_offset_data = root_metadata.get(root_asset_offset_metadata_key)
            self.root_asset_offset = Offset(pos=root_offset_data.get("pos"), quat=root_offset_data.get("quat"))
        else:
            self.root_asset_offset = None

        # Read target asset offset from metadata
        if target_asset_offset_metadata_key is not None:
            target_usd_path = self.target_asset.cfg.spawn.usd_path
            target_metadata = utils.read_metadata_from_usd_directory(target_usd_path)
            target_offset_data = target_metadata.get(target_asset_offset_metadata_key)
            self.target_asset_offset = Offset(pos=target_offset_data.get("pos"), quat=target_offset_data.get("quat"))
        else:
            self.target_asset_offset = None

    def __call__(
        self,
        env: ManagerBasedEnv,
        target_asset_cfg: SceneEntityCfg,
        root_asset_cfg: SceneEntityCfg = SceneEntityCfg("robot"),
        target_asset_offset_metadata_key: str | None = None,
        root_asset_offset_metadata_key: str | None = None,
        rotation_repr: str = "quat",
    ) -> torch.Tensor:
        target_body_idx = 0 if isinstance(self.target_asset_cfg.body_ids, slice) else self.target_asset_cfg.body_ids
        root_body_idx = 0 if isinstance(self.root_asset_cfg.body_ids, slice) else self.root_asset_cfg.body_ids

        target_pos = self.target_asset.data.body_link_pos_w.torch[:, target_body_idx].view(-1, 3)
        target_quat = self.target_asset.data.body_link_quat_w.torch[:, target_body_idx].view(-1, 4)
        root_pos = self.root_asset.data.body_link_pos_w.torch[:, root_body_idx].view(-1, 3)
        root_quat = self.root_asset.data.body_link_quat_w.torch[:, root_body_idx].view(-1, 4)

        if self.root_asset_offset is not None:
            root_pos, root_quat = self.root_asset_offset.combine(root_pos, root_quat)
        if self.target_asset_offset is not None:
            target_pos, target_quat = self.target_asset_offset.combine(target_pos, target_quat)

        target_pos_b, target_quat_b = math_utils.subtract_frame_transforms(root_pos, root_quat, target_pos, target_quat)

        if rotation_repr == "axis_angle":
            axis_angle = math_utils.axis_angle_from_quat(target_quat_b)
            return torch.cat([target_pos_b, axis_angle], dim=1)
        elif rotation_repr == "quat":
            return torch.cat([target_pos_b, target_quat_b], dim=1)
        else:
            raise ValueError(f"Invalid rotation_repr: {rotation_repr}. Must be one of: 'quat', 'axis_angle'")


def asset_link_velocity_in_root_asset_frame(
    env: ManagerBasedEnv,
    target_asset_cfg: SceneEntityCfg,
    root_asset_cfg: SceneEntityCfg = SceneEntityCfg("robot"),
):
    target_asset: RigidObject | Articulation = env.scene[target_asset_cfg.name]
    root_asset: RigidObject | Articulation = env.scene[root_asset_cfg.name]

    target_body_idx = 0 if isinstance(target_asset_cfg.body_ids, slice) else target_asset_cfg.body_ids

    root_quat_w = root_asset.data.root_quat_w.torch

    asset_lin_vel_b = math_utils.quat_apply_inverse(
        root_quat_w,
        target_asset.data.body_lin_vel_w.torch[:, target_body_idx].view(-1, 3),
    )
    asset_ang_vel_b = math_utils.quat_apply_inverse(
        root_quat_w,
        target_asset.data.body_ang_vel_w.torch[:, target_body_idx].view(-1, 3),
    )

    return torch.cat([asset_lin_vel_b, asset_ang_vel_b], dim=1)


def _as_torch(value) -> torch.Tensor:
    """Return ``value`` as a torch tensor.

    Isaac Lab 3.0 hands back warp-backed data from both asset ``.data`` properties
    (as :class:`ProxyArray`) and physics view accessors (as raw ``wp.array``).
    Neither supports torch instance methods such as ``view()`` -- ``wp.array.view()``
    is a dtype reinterpret with a different signature -- so convert explicitly.
    """
    if hasattr(value, "torch"):  # ProxyArray
        return value.torch
    if isinstance(value, wp.array):
        return wp.to_torch(value)
    return value


def get_material_properties(
    env: ManagerBasedRLEnv,
    asset_cfg: SceneEntityCfg,
):
    """Per-shape (static friction, dynamic friction, restitution), flattened."""
    asset: RigidObject | Articulation = env.scene[asset_cfg.name]
    return _as_torch(asset.root_view.get_material_properties()).view(env.num_envs, -1)


def get_mass(
    env: ManagerBasedRLEnv,
    asset_cfg: SceneEntityCfg,
):
    asset: RigidObject | Articulation = env.scene[asset_cfg.name]
    return _as_torch(asset.root_view.get_masses()).view(env.num_envs, -1)


def get_joint_friction(
    env: ManagerBasedRLEnv,
    asset_cfg: SceneEntityCfg,
):
    asset: RigidObject | Articulation = env.scene[asset_cfg.name]
    return asset.data.joint_friction_coeff.torch.view(env.num_envs, -1)


def get_joint_armature(
    env: ManagerBasedRLEnv,
    asset_cfg: SceneEntityCfg,
):
    asset: RigidObject | Articulation = env.scene[asset_cfg.name]
    return asset.data.joint_armature.torch.view(env.num_envs, -1)


def get_joint_stiffness(
    env: ManagerBasedRLEnv,
    asset_cfg: SceneEntityCfg,
):
    asset: RigidObject | Articulation = env.scene[asset_cfg.name]
    return asset.data.joint_stiffness.torch.view(env.num_envs, -1)


def get_joint_damping(
    env: ManagerBasedRLEnv,
    asset_cfg: SceneEntityCfg,
):
    asset: RigidObject | Articulation = env.scene[asset_cfg.name]
    return asset.data.joint_damping.torch.view(env.num_envs, -1)


def time_left(env) -> torch.Tensor:
    if hasattr(env, "episode_length_buf"):
        life_left = 1 - (env.episode_length_buf.float() / env.max_episode_length)
    else:
        life_left = torch.zeros(env.num_envs, device=env.device, dtype=torch.float)
    return life_left.view(-1, 1)


def process_image(
    env: ManagerBasedEnv,
    sensor_cfg: SceneEntityCfg = SceneEntityCfg("tiled_camera"),
    data_type: str = "rgb",
    process_image: bool = True,
    output_size: tuple = (224, 224),
) -> torch.Tensor:
    """Images of a specific datatype from the camera sensor.

    If the flag :attr:`normalize` is True, post-processing of the images are performed based on their
    data-types:

    - "rgb": Scales the image to (0, 1) and subtracts with the mean of the current image batch.
    - "depth" or "distance_to_camera" or "distance_to_plane": Replaces infinity values with zero.

    Args:
        env: The environment the cameras are placed within.
        sensor_cfg: The desired sensor to read from. Defaults to SceneEntityCfg("tiled_camera").
        data_type: The data type to pull from the desired camera. Defaults to "rgb".
        process_image: Whether to normalize the image. Defaults to True.

    Returns:
        The images produced at the last time-step
    """
    assert data_type == "rgb", "Only RGB images are supported for now."
    # extract the used quantities (to enable type-hinting)
    sensor: TiledCamera | Camera | RayCasterCamera = env.scene.sensors[sensor_cfg.name]

    # obtain the input image
    images = sensor.data.output[data_type].clone()

    start_dims = torch.arange(len(images.shape) - 3).tolist()
    s = start_dims[-1] if len(start_dims) > 0 else -1
    current_size = (images.shape[s + 1], images.shape[s + 2])

    # Convert to float32 and normalize in-place
    images = images.to(dtype=torch.float32)  # Avoid redundant .float() and .type() calls
    images.div_(255.0).clamp_(0.0, 1.0)  # Normalize and clip in-place
    images = images.permute(start_dims + [s + 3, s + 1, s + 2])

    if current_size != output_size:
        # Perform resize operation
        images = F.interpolate(images, size=output_size, mode="bilinear", antialias=True)

    # rgb/depth image normalization
    if not process_image:
        # Reverse the permutation
        reverse_dims = torch.argsort(torch.tensor(start_dims + [s + 3, s + 1, s + 2]))
        images = images.permute(reverse_dims.tolist())
        # Convert back to uint8 in-place
        images.mul_(255.0).clamp_(0, 255)  # Scale and clamp in-place
        images = images.to(dtype=torch.uint8)  # Type conversion (not in-place)

    # import matplotlib.pyplot as plt
    # img_0 = images[0].permute([1, 2, 0])
    # plt.imshow(img_0.cpu().numpy())
    # plt.savefig('saved_image_0.png', dpi=300, bbox_inches='tight')
    # img_1 = images[1].permute([1, 2, 0])
    # plt.imshow(img_1.cpu().numpy())
    # plt.savefig('saved_image_1.png', dpi=300, bbox_inches='tight')
    # img_2 = images[2].permute([1, 2, 0])
    # plt.imshow(img_2.cpu().numpy())
    # plt.savefig('saved_image_2.png', dpi=300, bbox_inches='tight')
    # img_3 = images[3].permute([1, 2, 0])
    # plt.imshow(img_3.cpu().numpy())
    # plt.savefig('saved_image_3.png', dpi=300, bbox_inches='tight')

    return images


def binary_force_contact(
    env: ManagerBasedEnv,
    sensor_cfg: SceneEntityCfg = SceneEntityCfg("joint_wrench"),
    body_name: str = "wrist_3_link",
    force_threshold: float = 25.0,
) -> torch.Tensor:
    """Binary contact detection from the incoming joint force norm at a body.

    Reads the force reported by a :class:`~isaaclab.sensors.JointWrenchSensor` on the
    robot, computes ||F|| and returns 1.0 if above threshold, else 0.0.

    Args:
        env: The environment.
        sensor_cfg: Scene entity config for the joint-wrench sensor on the robot.
        body_name: Name of the body to read the wrench from.
        force_threshold: Force norm threshold (N) for contact detection.

    Returns:
        Tensor of shape (num_envs, 1): 1.0 if contact, 0.0 otherwise.
    """
    sensor = env.scene.sensors[sensor_cfg.name]
    body_idx = sensor.find_bodies(body_name)[0][0]
    force_norm = torch.norm(sensor.data.force.torch[:, body_idx], dim=-1)  # (N,)
    contact = (force_norm > force_threshold).float()
    return contact.unsqueeze(-1)  # (N, 1)


class SymmetricPoseObs(ManagerTermBase):
    """Pose of an object in a reference frame, the same for every orientation its symmetry declares identical-looking.

    Output: position in the reference frame (3) + ``symmetry.orientation_features`` of its orientation there (6 with no
    symmetry, 15 for a 4-fold + flip object such as the peg, 18 for a 4-fold object without flip such as the peg hole).
    The symmetry comes from the ``symmetry`` param if given, else the ``symmetry`` block of the object's metadata.yaml.
    """

    def __init__(self, cfg: ObservationTermCfg, env: ManagerBasedEnv):
        super().__init__(cfg, env)
        from uwlab_tasks.manager_based.manipulation.omnireset.mdp import symmetry

        target_cfg: SceneEntityCfg = cfg.params["target_asset_cfg"]
        self.target: RigidObject = env.scene[target_cfg.name]
        override = cfg.params.get("symmetry")
        if override is not None:
            self.symmetry = symmetry.read_symmetry({"symmetry": override})
        else:
            self.symmetry = symmetry.read_symmetry(
                utils.read_metadata_from_usd_directory(self.target.cfg.spawn.usd_path)
            )

    def __call__(
        self, env: ManagerBasedEnv, target_asset_cfg: SceneEntityCfg, root_asset_cfg: SceneEntityCfg, symmetry=None
    ) -> torch.Tensor:
        from uwlab_tasks.manager_based.manipulation.omnireset.mdp import symmetry as sym_utils

        root: RigidObject | Articulation = env.scene[root_asset_cfg.name]
        root_idx = 0 if isinstance(root_asset_cfg.body_ids, slice) else root_asset_cfg.body_ids[0]
        pos, quat = math_utils.subtract_frame_transforms(
            root.data.body_link_pos_w.torch[:, root_idx],
            root.data.body_link_quat_w.torch[:, root_idx],
            self.target.data.body_link_pos_w.torch[:, 0],
            self.target.data.body_link_quat_w.torch[:, 0],
        )
        return torch.cat([pos, sym_utils.orientation_features(quat, self.symmetry)], dim=-1)


def position_difference_in_frame(
    env: ManagerBasedEnv, target_asset_cfg: SceneEntityCfg, origin_asset_cfg: SceneEntityCfg, frame_cfg: SceneEntityCfg
) -> torch.Tensor:
    """Target root position minus origin root position, expressed in the frame of ``frame_cfg`` (e.g. the wrist)."""
    frame: RigidObject | Articulation = env.scene[frame_cfg.name]
    idx = 0 if isinstance(frame_cfg.body_ids, slice) else frame_cfg.body_ids[0]
    target_pos = env.scene[target_asset_cfg.name].data.body_link_pos_w.torch[:, 0]
    origin_pos = env.scene[origin_asset_cfg.name].data.body_link_pos_w.torch[:, 0]
    return math_utils.quat_apply_inverse(frame.data.body_link_quat_w.torch[:, idx], target_pos - origin_pos)


class ObjectsPointCloud(ManagerTermBase):
    """Points on several objects' collider meshes, posed every step, in a reference frame. Output (E, sum n, 4):
    xyz plus a per-object label channel (e.g. -1 insertive, +1 receptive).

    A pool of ``pool_factor * num_points`` FPS points per object is sampled once; each env draws a random subset of
    ``num_points`` and redraws it at every reset (``resample_on_reset``), so point order carries no fixed identity.
    """

    def __init__(self, cfg: ObservationTermCfg, env: ManagerBasedEnv):
        super().__init__(cfg, env)
        p = cfg.params
        self.objects: list[RigidObject] = [env.scene[c.name] for c in p["object_cfgs"]]
        self.labels = [float(v) for v in p["labels"]]
        self.num_points = int(p.get("num_points", 64))
        pool = self.num_points * int(p.get("pool_factor", 8))
        self.ref_asset = env.scene[p.get("ref_cfg", SceneEntityCfg("robot")).name]
        self.pools, self.idx = [], []
        for obj in self.objects:
            pattern = obj.cfg.prim_path.replace("{ENV_REGEX_NS}", ".*")
            pts = utils.sample_object_point_cloud(
                num_envs=env.num_envs, num_points=pool, prim_path_pattern=pattern, device=str(env.device)
            )
            if pts is None:
                raise ValueError(f"No colliders found to sample points on {obj.cfg.prim_path}")
            pts = pts.expand(env.num_envs, -1, -1) if pts.shape[0] == 1 else pts
            self.pools.append(pts)
            self.idx.append(
                torch.rand(env.num_envs, pts.shape[1], device=env.device).argsort(dim=1)[:, : self.num_points]
            )
        self.label_tensor = torch.cat([torch.full((self.num_points, 1), lab, device=env.device) for lab in self.labels])

    def __call__(
        self,
        env: ManagerBasedEnv,
        object_cfgs: list[SceneEntityCfg],
        labels: list[float],
        num_points: int = 64,
        pool_factor: int = 8,
        ref_cfg: SceneEntityCfg | None = None,
        resample_on_reset: bool = True,
    ) -> torch.Tensor:
        if resample_on_reset and hasattr(env, "episode_length_buf"):
            reset = env.episode_length_buf == 0
            if reset.any():
                for k, pool in enumerate(self.pools):
                    n = int(reset.sum())
                    self.idx[k][reset] = torch.rand(n, pool.shape[1], device=pool.device).argsort(dim=1)[
                        :, : self.num_points
                    ]
        ref_pos, ref_quat = self.ref_asset.data.root_pos_w.torch, self.ref_asset.data.root_quat_w.torch
        out = []
        for obj, pool, idx in zip(self.objects, self.pools, self.idx):
            local = torch.gather(pool, 1, idx.unsqueeze(-1).expand(-1, -1, 3))
            q = obj.data.root_quat_w.torch.unsqueeze(1).expand(-1, self.num_points, -1)
            pts_w = math_utils.quat_apply(q, local) + obj.data.root_pos_w.torch.unsqueeze(1)
            out.append(
                math_utils.quat_apply_inverse(
                    ref_quat.unsqueeze(1).expand(-1, self.num_points, -1), pts_w - ref_pos.unsqueeze(1)
                )
            )
        pts = torch.cat(out, dim=1)
        return torch.cat([pts, self.label_tensor.unsqueeze(0).expand(pts.shape[0], -1, -1)], dim=-1)
