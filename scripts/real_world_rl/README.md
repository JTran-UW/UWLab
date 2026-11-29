# Real-world RL: best 1-env finetuning recipe (mix + guard + delay)

Online finetuning of a pretrained vision FlashSAC policy, one 160-step episode at a time, under a dynamics gap.
This supersedes `SIM2SIM_FINETUNE_RECIPE.md` (the older low-UTD base recipe).

**In one line:** UTD-1 FlashSAC (160 updates x batch 512 per episode, 1-step returns, 75% expert data) with frozen
BatchNorm, a separate frozen actor encoder, a critic target mixed with the frozen pretrained ("sim") critic plus a guard,
and the actor held still for the first 50 episodes.

## The recipe

| Setting | Value | Flag(s) |
|---|---|---|
| Updates per episode | 160 x batch 512 (UTD 1), actor every 2 critic updates | `RECIPE=utd1` in `sim1env/finetune.sh` |
| Returns | 1-step | `NSTEP=1` (`agent.algorithm.n_steps=1`); the expert buffer's `metadata.n_step` must match |
| Expert data | 75% of every batch from a 1-step expert buffer | `agent.algorithm.expert_ratio=0.75` |
| Learning rates | critic / encoder 3e-5 cosine to 1.5e-5, actor 5e-6, temperature 3e-5; fresh optimizers | `finetune.sh` defaults, `--reset_optimizers` on first start |
| BatchNorm | actor and critic use running statistics, never updated | `agent.algorithm.actor_bn=frozen agent.algorithm.critic_bn=frozen` |
| Actor encoder | separate copy of the encoder, frozen at the pretrained weights (the critic's encoder keeps training) | `agent.algorithm.actor_encoder=frozen` |
| Mix | critic TD target = (1 - w) * own target + w * frozen-sim-critic target, w annealed 1 -> 0 over 8000 updates (50 episodes) | `agent.algorithm.critic_backup=mix backup_mix_w0=1.0 backup_mix_w_end=0.0 backup_mix_anneal_updates=8000` |
| Guard | w = max(schedule, clip(gap / margin, 0, 1)), gap = batch mean of (sim target - own target) | `agent.algorithm.backup_mix_guard_margin=1.0` |
| Delay | no actor (or temperature) updates for the first 8000 updates (50 episodes) | `agent.algorithm.actor_delay_updates=8000` |
| Replay | 1M on CPU, saved with every checkpoint (requeue-safe) | `--save_replay --buffer_device cpu` |
| Off | aux loss, policy EMA, random warm-up, BC | `aux_group='' policy_ema=0.0 --no_random_warmup` |

Benchmark protocol used for every number below: physics randomization pinned at its midpoints (only the chosen gap
differs from training), nominal visuals (`UWLAB_NOMINAL_VISUALS=1`), and 128 extra envs that act deterministically
after every episode and are never stored (`--num_envs 129 --num_eval_envs 128`).

Example (Hyak, friction gap, narrow reset 158; `submit_hyak.sh` wraps `finetune.sh`):

```bash
export RECIPE=utd1 NSTEP=1 ITERS=100 SEED=0 STATE_IDX=158 GAP=1.0 UWLAB_NOMINAL_VISUALS=1 LOGGER=tensorboard \
  EXPERT=experts/<1-step expert buffer>.pt EXP=<experiment>
sbatch --requeue --open-mode=append -p <partition> -A <account> --gpus=1 -c 8 --mem=64G -t 4:00:00 -J ft_<name> \
  -o slurm_logs/%x_%j.out scripts/real_world_rl/sim1env/submit_hyak.sh <name> \
  env.events.dynamics_gap.params.peg_friction=3.5 env.events.dynamics_gap.params.socket_friction=1.2 \
  agent.algorithm.actor_bn=frozen agent.algorithm.critic_bn=frozen agent.algorithm.actor_encoder=frozen \
  agent.algorithm.critic_backup=mix agent.algorithm.backup_mix_w0=1.0 agent.algorithm.backup_mix_w_end=0.0 \
  agent.algorithm.backup_mix_anneal_updates=8000 agent.algorithm.backup_mix_guard_margin=1.0 \
  agent.algorithm.actor_delay_updates=8000 \
  <physics pins: material / mass / actuator / sysid / OSC-gain ranges set to their midpoints> \
  --num_envs 129 --num_eval_envs 128
```

Fixed-hole wide resets (hole at reset 158's pose, peg and arm anywhere, 2641 states): `STATE_IDX=` (empty) plus
`env.events.reset_from_reset_states.params.dataset_dir=datasets/OmniReset_fixedhole`.

## Results

### Narrow reset 158, 3 seeds, 100 episodes (run5 vision policy)

Deterministic eval success (128 envs): mean over the run / worst 10-episode average / last 10 episodes, 3-seed average.

| Gap | SAC recipe | SAC + delay | **mix + guard + delay** |
|---|---|---|---|
| friction (peg mu 3.5, hole mu 1.2), start ~0.65 | 0.683 / 0.27 / 0.887 | 0.636 / 0.30 / 0.564 | **0.805 / 0.63 / 0.991** |
| mass (2 kg), start ~0.86 | 0.560 / 0.07 / 0.766 | 0.790 / 0.45 / 0.904 | **0.908 / 0.84 / 0.983** |

All three use frozen BN and the separate frozen actor encoder. Seed spread of mix + guard + delay is 0.002-0.005 on the
mean, against 0.03-0.11 for SAC.

### Wide and fixed-hole resets, friction gap, 2 seeds (run5 vision policy)

Frozen 1024-episode evals of the final checkpoint (seed 0 / seed 1):

| Trained on | wide | fixed-hole | reset 158 |
|---|---|---|---|
| no finetuning | 0.707 | 0.649 | 0.631 |
| wide resets, 150 episodes | 0.875 / 0.853 | 0.880 / 0.836 | 0.904 / 0.976 |
| wide resets, 400 episodes | 0.907 / 0.906 | 0.926 / 0.904 | 0.894 / 0.950 |
| fixed-hole resets, 150 episodes | 0.843 / 0.822 | 0.938 / 0.911 | 0.981 / 0.896 |

Critic x actor on fixed-hole resets (success over the last 25 training episodes):

| Critic | Q-gradient actor | ref-policy AWAC actor |
|---|---|---|
| mix + guard (+ delay) | **0.931 / 0.886** | 0.686 / 0.723 |
| own TD | collapses: 0.280 / 0.237 | 0.691 / 0.732 |

Only the mix critic together with the Q-gradient actor works on wide resets.

### DINOv3-tail LayerNorm checkpoints, friction gap, narrow reset 158, 1 seed, 100 episodes

These runs used a port of this recipe onto the DINO-token / LayerNorm FlashSAC code (not on this branch).

| Checkpoint | Method | Start | Last 10 | Worst 10-episode average |
|---|---|---|---|---|
| SAC-trained (BC removed) | **mix + guard + delay** | 0.90 | **0.98** | 0.88 |
| SAC-trained | SAC recipe | 0.88 | 0.96 | 0.63 (crashed to 0.33, recovered) |
| SAC-trained | ref-policy AWAC | 0.88 | 0.92 | 0.88 |
| SAC-trained | SAC, no gap (control) | 0.99 | 0.99 | 0.98 |
| BC-regularized (BC weight 1.0) | mix + guard + delay | 0.61 | 0.71 (peak 0.82) | 0.53 |

## Why each piece is there

- **Delay:** early actor updates follow a critic fit on very little in-gap data. With the actor frozen the critic adapts
  first; the large gain comes within ~10 episodes of release (SAC + delay shows the same jump).
- **Mix + guard:** keeps the gain after release. SAC + delay jumps too, then collapses in 5 of 6 seeds. After the
  schedule ends the guard never switches off: w settles at about 0.06-0.15, so the critic's own errors are trusted for
  roughly 1/w steps before the sim prior takes over.
- **Separate frozen actor encoder:** with a shared encoder the critic loss alone moves the deployed policy. With actor
  LR 0, a shared encoder still wrecked the policy (mass 0.79 -> 0.02).
- **Frozen BatchNorm:** the actor's running statistics drift even at actor LR 0, and a training-mode critic depends on
  batch composition (at a 75% expert ratio its state ranking and action gradients differ from the pretrained critic's).
- **1-step returns and 75% expert data:** n = 3 never took off; a 5% expert ratio collapses.

## Checks before trusting a run

- **Plumbing run:** the same command with actor LR 0 (`ALR=0.0`, temperature LR 0) must hold the frozen start level.
- **Judge by frozen evals.** Logged training success can differ from what a frozen checkpoint does.
- **Value floor:** under the combined gap the critic sat at its lowest representable value; `critic_min_v` (extends the
  support) and `critic_entropy=false` address it.
- **Export with the actor's encoder** for any run with a separate actor encoder; exporting the critic's encoder pairs
  the actor with the wrong features.

## Real robot

`train.py --config configs/<real config>.yaml` runs learner, actor and labeler as separate processes over a file queue
(`protocol.py`): episodes and operator labels in, policies out. Rewards are 0.1 x operator success plus action
penalties; time-outs are truncations, safety stops terminations. The mix critic's prior is the pretrained checkpoint's
own critic, so the recipe needs no simulator on the robot. The 50-episode delay is 50 real episodes.
