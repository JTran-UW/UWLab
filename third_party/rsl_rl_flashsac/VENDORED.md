# Vendored rsl_rl_flashsac

Patched copy of [Holiday-Robot/rsl_rl_flashsac](https://github.com/Holiday-Robot/rsl_rl_flashsac) at
`9822b1b7e0b5cce45e7f79d6b3e2c169fa042faa` (BSD-3-Clause, see `LICENSE` and `licenses/`).

Local changes (`algorithms/flash_sac.py`, `modules/flash_sac_layers.py`, `runners/off_policy_runner.py`,
`storage/torch_buffer.py`, `isaaclab_flashsac/rl_cfg.py`) are required by `uwlab_rl.flashsac`, e.g.
`_sync_running_stats` for multi-GPU training. Only the `isaaclab_flashsac` modules UWLab imports are kept
(`rl_cfg`, `wrapper`, `deploy_export`); the upstream example tasks and motion assets are dropped.

Installed by `./uwlab.sh --install` (or `pip install --no-deps -e third_party/rsl_rl_flashsac`).
