# Copyright (c) 2024-2026, The UW Lab Project Developers. (https://github.com/uw-lab/UWLab/blob/main/CONTRIBUTORS.md).
# All Rights Reserved.
#
# SPDX-License-Identifier: BSD-3-Clause

"""Real-world RL labeler process: labels every episode in the queue, in order, with the configured labeler.

    python labeler.py --config <exp>.yaml
"""

from __future__ import annotations

import argparse
import os
import sys
import time

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
import protocol  # noqa: E402
from labelers.base import Labeler, make_labeler  # noqa: E402


def run_labeler(labeler: Labeler, root: str, max_episodes: int, poll: float = 0.5, idle_timeout: float = 0.0,
                log=print) -> int:
    idx, idle_since = 0, time.time()
    while idx < max_episodes:
        if os.path.exists(protocol.label_path(root, idx)):  # restart: already labeled
            idx += 1
            continue
        if not os.path.exists(protocol.episode_path(root, idx)):
            stop = protocol.read_stop(root)
            if stop is not None and idx >= stop:
                log(f"[labeler] actor stopped at {stop} episodes: exiting")
                break
            if idle_timeout and time.time() - idle_since > idle_timeout:
                break
            time.sleep(poll)
            continue
        ep = protocol.read_episode(root, idx)
        reward, success = labeler.label(ep)
        protocol.write_label(root, idx, reward, success, source=type(labeler).__name__)
        log(f"[labeler] ep {idx}: return {float(reward.sum()):.3f} success_steps {int(success.sum())}")
        idx, idle_since = idx + 1, time.time()
    return idx


def main() -> None:
    import yaml

    p = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    p.add_argument("--config", required=True)
    a = p.parse_args()
    with open(a.config) as f:
        cfg = yaml.safe_load(f)
    lc = cfg["labeler"]
    run_labeler(make_labeler(lc), cfg["root"], cfg["actor"]["max_episodes"], lc.get("poll", 0.5),
                lc.get("idle_timeout", 0.0), log=lambda s: print(s, flush=True))


if __name__ == "__main__":
    main()
