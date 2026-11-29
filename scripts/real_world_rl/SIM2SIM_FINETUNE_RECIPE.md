# Sim2sim finetuning recipe (FlashSAC-RGB, 1 env)

> **Superseded:** the current best recipe (UTD 1 with mix + guard + delay) is in [README.md](README.md). This file documents the older base recipe.

Best recipe so far for finetuning a pretrained vision FlashSAC policy online, one episode at a time, under a dynamics gap.
It is the recipe the real-robot run uses (`configs/ur5e_real_clip_n1.yaml`).

**In one line:** base FastSAC recipe (low UTD: 10 updates x batch 3072 per 160-step episode), **1-step returns (n=1)**, 75% expert
data from an n=1 expert buffer, constant small LRs, learned critic backup (**no SGFT**), no aux loss, no policy EMA.

**Result:** run `narrow_nstep1_s0` (Hyak, seed 0): training success **0.54 -> 0.98** (first vs last 50 episodes, 880 episodes).

## Setup

| | |
|---|---|
| Init policy | `checkpoints/run5_sparse_m19999/model_19999.pt` (sparse-reward vision FlashSAC, Real2Sim-v4 cameras, ArmJoints 19-D state) |
| Task | `OmniReset-Ur5eRobotiq2f85-RelCartesianOSC-Vision-FlashSAC-WristSide-Sysid-Aux-RGB-Real2SimV4-ArmJoints-VisRand4s-v0`, `presets=newton_mjwarp,newton_renderer`, `njmax=400`, peg / peghole |
| Reward | sparse: success reward + action penalties only (`ee_asset_distance=null`, `dense_success_reward=null`) |
| Dynamics gap | OSC gains x2.5 (`env.events.dynamics_gap.params.osc_kp_{xyz,rpy}_scale=2.5`); init policy ~0.55 success from the narrow reset |
| Resets | narrow: one reset state (`ObjectAnywhereEEAnywhere`, `state_indices=[158]`) |
| Envs | 1 env, 160-step episodes (10 Hz), one learning iteration per episode, 1000 episodes |

## Recipe

| Setting | Value | Notes |
|---|---|---|
| Updates per episode | 10 (`num_mini_batches=10`, `num_learning_epochs=1`) | UTD = 10 / 160 = **0.0625** |
| Mini-batch | **3072** | |
| Actor update period | every **4** critic updates | 2-3 actor steps per episode |
| n-step | **n = 1** (`agent.algorithm.n_steps=1`) | the expert buffer's metadata `n_step` must match |
| Critic backup | learned (default) | **no SGFT** (`critic_backup=frozen_soft` is worse, see below) |
| Expert data | ratio **0.75**, n=1 buffer `experts/omnireset_newton_symppo_ft2500_flashsac_rgbcolor_wristside_sysid_aux_real2sim_v4_armjoints_visrandperstep_sparse_nstep1.pt` | collected with the PPO state expert `newton_symmetry_ppo_finetuned_model2500.pt` (`sim1env/collect_nstep1.sh` + `finalize_nstep1.sh`); 325,632 transitions, ~0.98 success; md5 `75b0d5ab1e6c...`; CPU, no mmap |
| Replay | 1M, CPU, `buffer_min_length=160` (training starts after the first episode) | `--save_replay` for requeue-safe resumes |
| LRs | critic / encoder **3e-5 constant** (init = peak = end, no warmup), actor **5e-6**, temperature **3e-5** | |
| Optimizers | fresh (`--reset_optimizers` on the first start) | |
| Policy EMA | 0.0 (off) | the actor acts with the live weights |
| Aux loss | off (`aux_group=''`) | |
| Exploration | FlashSAC `act()` (temporally correlated noise), `--no_random_warmup` | |
| Encoder | 2 cameras, width 0.55 (as pretrained) | |
| Inherited from pretraining `agent.yaml` | gamma 0.99, critic tau 0.01, encoder EMA 0.05, distributional critic 101 bins on [-5, 35], target entropy from `temp_target_sigma` 0.15 | not overridden |

Wall clock: ~45 s/episode on Hyak, ~26.5 s/episode on a Tillicum H200 (1000 episodes = 7.5-12.5 h).

## Training success (`narrow_nstep1_s0`, end-of-episode success per 100 episodes)

| Episodes | 0-99 | 100-199 | 200-299 | 300-399 | 400-499 | 500-599 | 600-699 | 700-799 | 800-879 |
|---|---|---|---|---|---|---|---|---|---|
| Success | 0.56 | 0.67 | 0.74 | 0.79 | 0.93 | 0.97 | 0.97 | 0.98 | 0.97 |

wandb: project `sim2sim_1env` (runs `cukyr18l` 0-645 + `2il9sfeb` 626-878, the run requeued once).

## What did not work (same setup, one change each)

| Variant | Change | Result |
|---|---|---|
| Control | n = 3 (the pretraining default) | ~0.4-0.7, no clear climb |
| UTD 1 | 160 updates x batch 512 per episode, actor every 2, cosine LRs to 0.5x | collapsed (with n = 3 and with n = 1) |
| Best-of-N actor | `actor_update=best_of_n`, N = 16, MSE | 0.42 -> 0.06; deterministic eval on state 158 0.65 -> 0.00 by ckpt 700 |
| SGFT | `critic_backup=frozen_soft` (frozen sim critic as the bootstrap) | 0.52 -> 0.94-0.95: slower early and below the baseline's 0.97-0.98; critic loss falls (1.89 -> 1.80) while the baseline's rises (1.98 -> 2.30) |

Main lessons: **n = 1 matters most** (n = 3 never takes off), and **keep the update budget low** (UTD 1 collapses).

## Run it

Hyak (preemptible; the training job, a continuation and the checkpoint evals are chained; every restart resumes from the newest
readable `model_*.pt` + `replay_latest.pt`):

```bash
cd /gscratch/weirdlab/profjat/uwlab_rwrl
C="-p ckpt-all -A ckpt-weirdlab --gpus=1 -c 8 --mem=64G"
export NSTEP=1 SEED=0 EXPERT=experts/omnireset_newton_symppo_ft2500_flashsac_rgbcolor_wristside_sysid_aux_real2sim_v4_armjoints_visrandperstep_sparse_nstep1.pt
S=scripts/real_world_rl/sim1env/submit_hyak.sh; N=narrow_nstep1_s0
j=$(sbatch --parsable --requeue --open-mode=append $C -t 12:00:00 -J ft_$N -o slurm_logs/%x_%j.out $S $N)
c=$(sbatch --parsable --requeue --open-mode=append --dependency=afterany:$j $C -t 12:00:00 -J ft_$N -o slurm_logs/%x_%j.out $S $N)
SCRIPT=eval_ckpts.sh sbatch --parsable --dependency=afterok:$c $C -t 6:00:00 -J ev_$N -o slurm_logs/%x_%j.out $S $N
```

- Tillicum: same `submit_hyak.sh` with `UWLAB_DIR=/gpfs/scrubbed/profjat/uwlab_rwrl SIF=/gpfs/scrubbed/profjat/sif/uwlab_isaaclab31_cu130.sif JIT_CACHE_ROOT=/gpfs/scrubbed/profjat/jitcache` and `-A weirdlab -p gpu-h200 --qos=normal --gpus=1 --cpus-per-task=8 --mem=192G -t 12:00:00 --no-requeue`.
- Locally / ur5e: `RUNNER="bash run_sif31.sh" NSTEP=1 EXPERT=... bash scripts/real_world_rl/sim1env/finetune.sh <name>`.
- Knobs in `finetune.sh`: `STATE_IDX` (158; `""` = all resets), `GAP` (2.5), `ITERS` (1000), `SEED`, `INIT`, `RECIPE` (`base` = this recipe), `AUX` (`off`).
- Evals (`sim1env/eval_ckpts.sh`): deterministic success, 1,024 episodes per checkpoint, on state 158 and on all resets under the gap, plus all resets without the gap for the init and final checkpoints; results in `<run>/evals/*.json`.

## Real robot

`configs/ur5e_real_clip_n1.yaml` runs the same recipe through the modular actor / labeler / learner pipeline (`learner.py`):
`recipe_1env.yaml` + `--utd 0.0625` (10 updates per 160 steps) + `mini_batch_size=3072`, `actor_update_period=4`,
`n_steps=1`, 1M CPU replay, `learning_rate_end=3e-5` (constant), with the clip 4x1k model_19999 as the init and the clip n=1
expert buffer. Its resolved learner config was diffed against `narrow_nstep1_s0`: identical apart from the init checkpoint
and expert buffer.
