# Copyright (c) 2024-2026, The UW Lab Project Developers. (https://github.com/uw-lab/UWLab/blob/main/CONTRIBUTORS.md).
# All Rights Reserved.
#
# SPDX-License-Identifier: BSD-3-Clause

from isaaclab.utils import configclass
from isaaclab_flashsac.rl_cfg import FlashSACActorCfg, FlashSACCriticCfg, FlashSACRunnerCfg
from isaaclab_tasks.utils import preset

from uwlab_rl.flashsac import FlashSACDemoAlgorithmCfg, FlashSACRGBAlgorithmCfg

# per action dim: the Newton symmetric PPO expert's p99 |action| (x y z rx ry rz gripper), so ~1% of it clips
EXPERT_P99_ACTION_BOUNDS = (4.77, 8.78, 8.01, 12.78, 14.39, 9.16, 8.89)
# the same for the sysid-finetuned PPO expert (model_2500) under the eval OSC action of the max-sysid tasks
SYSID_EXPERT_P99_ACTION_BOUNDS = (17.04, 16.88, 27.88, 16.03, 20.52, 6.46, 11.53)
RESNET18_IMAGENET_WEIGHTS = "/workspace/uwlab/checkpoints/resnet18-f37072fd.pth"


@configclass
class FlashSACRGBBaseRunnerCfg(FlashSACRunnerCfg):
    """Base FlashSAC-RGB recipe: 16 updates of 1024 per step, raw rewards on a [-5, 35] C51 support, gamma 0.97,
    3-step returns, tau 0.01, actor every 2nd update, alpha 0.01 / target sigma 0.15, cosine LR 3e-4 -> 1.5e-4."""

    logger = "tensorboard"
    max_iterations = 29297
    save_interval = 400
    init_at_random_ep_len = False
    obs_groups = {"actor": ["image", "state"], "critic": ["image", "state"]}
    action_bound = "scalar"
    action_bound_scale = 1.0
    actor = FlashSACActorCfg(num_blocks=2, hidden_dim=128, log_std_min=-10.0, log_std_max=2.0)
    critic = FlashSACCriticCfg(num_blocks=2, hidden_dim=256, num_bins=101, min_v=-5.0, max_v=35.0)
    algorithm = FlashSACRGBAlgorithmCfg(
        replay_buffer_size=1_024_000,
        buffer_min_length=10_240,
        buffer_obs_dtype="float16",
        num_learning_epochs=1,
        num_mini_batches=16,
        mini_batch_size=1024,
        learning_rate_init=3e-4,
        learning_rate_peak=3e-4,
        learning_rate_end=1.5e-4,
        learning_rate_warmup_steps=0,
        actor_update_period=2,
        critic_target_update_tau=0.01,
        temp_initial_value=0.01,
        temp_target_sigma=0.15,
        gamma=0.97,
        n_steps=3,
        normalize_reward=False,
        use_amp=False,
        expert_ratio=0.2,
    )


@configclass
class FlashSACStateBaseRunnerCfg(FlashSACRGBBaseRunnerCfg):
    """The base FlashSAC-RGB recipe on state observations."""

    obs_groups = {"actor": ["policy"], "critic": ["critic"]}
    algorithm = FlashSACDemoAlgorithmCfg(
        replay_buffer_size=1_024_000,
        buffer_min_length=10_240,
        num_learning_epochs=1,
        num_mini_batches=16,
        mini_batch_size=1024,
        learning_rate_init=3e-4,
        learning_rate_peak=3e-4,
        learning_rate_end=1.5e-4,
        learning_rate_warmup_steps=0,
        actor_update_period=2,
        critic_target_update_tau=0.01,
        temp_initial_value=0.01,
        temp_target_sigma=0.15,
        gamma=0.97,
        n_steps=3,
        normalize_reward=False,
        use_amp=False,
        expert_ratio=0.2,
    )


@configclass
class OmniReset_FlashSACStateRunnerCfg(FlashSACStateBaseRunnerCfg):
    """Control: the FlashSAC state recipe unchanged except gamma 0.99, 5% expert demos and per-dim action bounds.

    Set ``agent.algorithm.expert_buffer_path``; collect it with scripts/tools/collect_flashsac_expert_buffer.py.
    """

    experiment_name = "ur5e_robotiq_2f85_omnireset_flashsac_state"
    obs_groups = {"actor": ["policy"], "critic": ["critic"]}
    action_bound_scale = EXPERT_P99_ACTION_BOUNDS

    def __post_init__(self):
        super().__post_init__()
        self.algorithm.gamma = 0.99
        self.algorithm.expert_ratio = 0.05


@configclass
class OmniReset_FlashSACDinoRunnerCfg(OmniReset_FlashSACStateRunnerCfg):
    """The state recipe on frozen DINOv2 camera features + 3-frame ``vision_state``; 4096 envs, 1.31M fp16 buffer."""

    experiment_name = "ur5e_robotiq_2f85_omnireset_flashsac_dino"
    obs_groups = {"actor": ["dino", "vision_state"], "critic": ["dino", "vision_state"]}

    def __post_init__(self):
        super().__post_init__()
        self.algorithm.replay_buffer_size = 1_310_720
        self.algorithm.buffer_obs_dtype = "float16"


@configclass
class OmniReset_FlashSACRGBRunnerCfg(FlashSACRGBBaseRunnerCfg):
    """The FlashSAC-RGB recipe with the state control's changes: gamma 0.99, 5% expert demos, per-dim bounds.

    Agent input: the stacked front + wrist cameras (``image``, stored as uint8) and the 25-D ``vision_state``.
    """

    experiment_name = "ur5e_robotiq_2f85_omnireset_flashsac_rgb"
    obs_groups = {"actor": ["image", "vision_state"], "critic": ["image", "vision_state"]}
    action_bound_scale = EXPERT_P99_ACTION_BOUNDS

    def __post_init__(self):
        super().__post_init__()
        self.algorithm.gamma = 0.99
        self.algorithm.expert_ratio = 0.05
        self.algorithm.image_group = "image"
        self.algorithm.state_group = "vision_state"
        self.algorithm.buffer_obs_dtype = {"image": "uint8"}


@configclass
class OmniReset_FlashSACRGB4096RunnerCfg(OmniReset_FlashSACRGBRunnerCfg):
    """Best vision recipe (2026-10-22 sweep ``fsac_rgb_g_b1024_u16_s1``, ~97% full-reset success in ~1.1 h on one L40):
    the RGB recipe at 4096 envs with a 1.31M replay buffer; batch 1024, 16 updates per 4096-env iteration.

    Run with ``--num_envs 4096 --enable_cameras presets=newton_mjwarp,newton_renderer
    env.sim.physics.solver_cfg.njmax=400 env.scene.insertive_object=peg env.scene.receptive_object=peghole
    env.scene.front_camera.spawn.focal_length=26.4`` and
    ``agent.algorithm.expert_buffer_path=<omnireset_newton_symppo_flashsac_rgb.pt>``.
    """

    def __post_init__(self):
        super().__post_init__()
        self.algorithm.replay_buffer_size = 1_310_720


@configclass
class OmniReset_FlashSACRGB4096SysidRunnerCfg(OmniReset_FlashSACRGB4096RunnerCfg):
    """The 4096-env pixel recipe at max sysid: action bounds from the sysid-finetuned expert."""

    action_bound_scale = SYSID_EXPERT_P99_ACTION_BOUNDS


@configclass
class OmniReset_FlashSACDinoSysidRunnerCfg(OmniReset_FlashSACDinoRunnerCfg):
    """The DINO recipe at max sysid: action bounds from the sysid-finetuned expert."""

    action_bound_scale = SYSID_EXPERT_P99_ACTION_BOUNDS


@configclass
class OmniReset_FlashSACRGB4096SysidAuxRunnerCfg(OmniReset_FlashSACRGB4096SysidRunnerCfg):
    """The max-sysid pixel recipe plus the auxiliary state-prediction loss on the ``aux_state`` group (choose the head
    and weight with ``agent.algorithm.aux_head=linear|mlp agent.algorithm.aux_weight=<w>``)."""

    def __post_init__(self):
        super().__post_init__()
        self.algorithm.aux_group = "aux_state"


@configclass
class OmniReset_FlashSACVisionRunnerCfg(OmniReset_FlashSACRGB4096SysidAuxRunnerCfg):
    """FlashSAC vision recipe for the ``Vision-FlashSAC-VisRand`` / ``-NoVisRand`` tasks. The encoder is chosen with
    ``presets=`` (the env side switches with it):

    - default: wide CNN (``pixel``, width 2) on the 64 px side + wrist RGB images
    - ``resnet_frozen``: ImageNet ResNet-18 per camera, trunks frozen, projections trained
    - ``resnet``: the same ResNet-18 trunks trained at 0.1x the encoder LR
    - ``dino_map``: frozen DINOv3 ViT-S/16 patch tokens (128 px, computed in the env) through a trained MAP head
    """

    obs_groups = preset(
        default={"actor": ["image", "vision_state"], "critic": ["image", "vision_state"]},
        dino_map={"actor": ["dino_tokens", "vision_state"], "critic": ["dino_tokens", "vision_state"]},
    )

    def __post_init__(self):
        super().__post_init__()
        alg = self.algorithm
        alg.encoder_num_cameras = 2
        alg.encoder_type = preset(default="pixel", resnet_frozen="resnet18", resnet="resnet18", dino_map="map")
        alg.encoder_width = preset(default=2.0, resnet_frozen=1.0, resnet=1.0, dino_map=1.0)
        alg.encoder_weights = preset(
            default="", resnet_frozen=RESNET18_IMAGENET_WEIGHTS, resnet=RESNET18_IMAGENET_WEIGHTS, dino_map=""
        )
        alg.encoder_backbone_lr_scale = preset(default=0.1, resnet_frozen=0.0, resnet=0.1, dino_map=0.1)
        alg.image_group = preset(default="image", dino_map="dino_tokens")
        alg.buffer_obs_dtype = preset(default={"image": "uint8"}, dino_map={"dino_tokens": "float16"})
        alg.image_aug = preset(default=alg.image_aug, dino_map=False)  # dino_map: augmented in the env, before DINO
        alg.map_queries = 8
        alg.replay_audit_every = preset(default=alg.replay_audit_every, dino_map=0)
        alg.replay_buffer_size = preset(default=alg.replay_buffer_size, dino_map=300_000)
