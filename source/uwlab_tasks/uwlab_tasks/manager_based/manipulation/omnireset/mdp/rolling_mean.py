# Copyright (c) 2024-2026, The UW Lab Project Developers. (https://github.com/uw-lab/UWLab/blob/main/CONTRIBUTORS.md).
# All Rights Reserved.
#
# SPDX-License-Identifier: BSD-3-Clause

from __future__ import annotations

import torch


class RollingMean:
    """Mean of the last ``window`` pushed values (fewer until the window fills)."""

    def __init__(self, window: int, device: str | torch.device = "cpu"):
        self.ring = torch.zeros(max(int(window), 1), device=device)
        self.next, self.filled = 0, 0

    def push(self, values: torch.Tensor) -> None:
        values = values.flatten().to(self.ring)
        n = self.ring.numel()
        if values.numel() >= n:  # only the newest window survives
            self.ring.copy_(values[-n:].roll(self.next))
            self.filled = n
            return
        idx = (self.next + torch.arange(values.numel(), device=self.ring.device)) % n
        self.ring[idx] = values
        self.next = (self.next + values.numel()) % n
        self.filled = min(self.filled + values.numel(), n)

    def mean(self) -> float | None:
        return self.ring[: self.filled].mean().item() if self.filled else None
