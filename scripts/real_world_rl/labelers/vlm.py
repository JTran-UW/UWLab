# Copyright (c) 2024-2026, The UW Lab Project Developers. (https://github.com/uw-lab/UWLab/blob/main/CONTRIBUTORS.md).
# All Rights Reserved.
#
# SPDX-License-Identifier: BSD-3-Clause

"""End-of-episode success labels from a local open-weights vision-language model (Hugging Face transformers).

One request sees ``n_frames`` timesteps spread over the episode (side | wrist views, stamped with the step index) and
returns whether the peg was ever seated in the hole, the first timestep it was, and whether it is still seated at the
end. If it was, a refine request looks at every recorded step between the two sampled timesteps around that first
success. Labels: success from the first seated step to the end (the sim's success reward accrues while the peg stays
aligned), reward = success x success_reward (+ the action / joint-velocity penalties when ``penalty_fn`` is given).
"""

from __future__ import annotations

import json
import os
from dataclasses import dataclass

import numpy as np
from PIL import Image, ImageDraw

from .base import Labeler

SYSTEM = """You label robot manipulation episodes for reinforcement learning.

The scene: a UR5e arm with a Robotiq 2-finger gripper on a table. The task is peg-in-hole insertion: the gripper must \
pick up a small rectangular peg and insert it into the matching rectangular hole of a receptacle block on the table.

You see timesteps of one episode in order. Each image shows two cameras side by side at the same timestep: an external \
side camera (left) and a camera on the gripper's wrist (right). The step index is printed on each image.

An episode SUCCEEDS at a timestep when the peg is seated in the hole: the peg is inside the hole, aligned with it, and \
pushed down into the receptacle (not resting on top of it, not tilted half-in, not next to it). Holding the peg above \
or near the hole does not count. A seated peg is taller than the hole is deep, so its top normally sticks out above \
the receptacle; the gripper may still hold it or may have let go. Colors, textures and lighting vary between episodes. \
Judge from what is visible; when the views disagree, trust the one that shows the peg and hole most clearly. Be \
strict: a near miss is a failure."""

ANSWER_FORMAT = (
    'Answer with only a JSON object, no other text: {"evidence": "<one or two sentences on what you see at the end and '
    'at the first seated step>", "inserted_at_any_point": true|false, "first_inserted_step": <step index of the first '
    'timestep where the peg is seated, -1 if never>, "inserted_at_end": true|false, "confidence": "low"|"medium"|"high"}')
KEYS = {"evidence": str, "inserted_at_any_point": bool, "first_inserted_step": int, "inserted_at_end": bool,
        "confidence": str}


def parse_answer(text: str) -> dict:
    """The last JSON object in the reply that has the answer keys, type-checked."""
    dec, found = json.JSONDecoder(), None
    for i, ch in enumerate(text):
        if ch != "{":
            continue
        try:
            out, _ = dec.raw_decode(text[i:])
        except json.JSONDecodeError:
            continue
        if isinstance(out, dict) and all(k in out for k in KEYS):
            try:
                out["first_inserted_step"] = int(out["first_inserted_step"])
            except (TypeError, ValueError):
                continue
            if all(isinstance(out[k], t) for k, t in KEYS.items()):
                found = out
    if found is None:
        raise ValueError(f"no valid answer in: {text[-400:]!r}")
    return found


class LocalVLM:
    """A Hugging Face image-text-to-text chat model on one GPU (bf16), greedy decoding."""

    def __init__(self, model_id: str = "Qwen/Qwen3.5-9B", device: str = "cuda:0", max_new_tokens: int = 1024,
                 enable_thinking: bool = False):
        import torch
        from transformers import AutoModelForImageTextToText, AutoProcessor

        self.torch, self.model_id, self.max_new_tokens = torch, model_id, max_new_tokens
        self.enable_thinking = enable_thinking
        self.processor = AutoProcessor.from_pretrained(model_id)
        self.model = AutoModelForImageTextToText.from_pretrained(model_id, dtype=torch.bfloat16, device_map=device).eval()

    def generate(self, system: str, content: list) -> tuple[str, dict]:
        messages = [{"role": "system", "content": [{"type": "text", "text": system}]},
                    {"role": "user", "content": content}]
        inputs = self.processor.apply_chat_template(
            messages, add_generation_prompt=True, tokenize=True, return_dict=True, return_tensors="pt",
            enable_thinking=self.enable_thinking).to(self.model.device)
        with self.torch.inference_mode():
            out = self.model.generate(**inputs, max_new_tokens=self.max_new_tokens, do_sample=False)
        new = out[0, inputs["input_ids"].shape[1]:]
        text = self.processor.decode(new, skip_special_tokens=True)
        return text, {"input_tokens": int(inputs["input_ids"].shape[1]), "output_tokens": int(new.shape[0])}


@dataclass
class Frames:
    """An episode's recorded timesteps: steps[k] -> (side HxWx3 uint8, wrist HxWx3 uint8) via get(k)."""

    steps: list
    get: object
    T: int


def tile(side: np.ndarray, wrist: np.ndarray, step: int, size: int) -> Image.Image:
    a = Image.fromarray(side).resize((size, size), Image.BILINEAR)
    b = Image.fromarray(wrist).resize((size, size), Image.BILINEAR)
    im = Image.new("RGB", (2 * size, size))
    im.paste(a, (0, 0))
    im.paste(b, (size, 0))
    d = ImageDraw.Draw(im)
    d.rectangle([0, 0, 130, 26], fill=(0, 0, 0))
    d.text((6, 6), f"step {step}", fill=(255, 255, 0))
    return im


def pick(n_total: int, n: int) -> list:
    """n indices spread evenly over [0, n_total), always including the last."""
    if n_total <= n:
        return list(range(n_total))
    return sorted(set(np.linspace(0, n_total - 1, n).round().astype(int).tolist()))


class VLMLabeler(Labeler):
    def __init__(self, vlm=None, n_frames: int = 12, refine: bool = True, refine_frames: int = 10, tile_size: int = 448,
                 success_reward: float = 0.1, penalty_fn=None, dry_run_dir: str | None = None, frames_fn=None,
                 references: list | None = None, **vlm_kw):
        self.n_frames, self.refine, self.refine_frames, self.tile_size = n_frames, refine, refine_frames, tile_size
        self.success_reward, self.penalty_fn, self.dry_run_dir, self.frames_fn = success_reward, penalty_fn, dry_run_dir, frames_fn
        self.vlm = vlm if vlm is not None or dry_run_dir is not None else LocalVLM(**vlm_kw)
        self.usage = {"input_tokens": 0, "output_tokens": 0, "requests": 0, "retries": 0, "seconds": 0.0}
        self.raw = []
        self.references = references or []  # [(PIL tile, caption)] shown before every episode

    # ------------------------------------------------------------------ one request
    def _ask(self, frames: Frames, idx: list, question: str, tag: str) -> dict:
        content = []
        if self.references:
            content.append({"type": "text", "text": "Reference examples from other episodes (not the episode to label):"})
            for im, caption in self.references:
                content.append({"type": "text", "text": caption})
                content.append({"type": "image", "image": im})
            content.append({"type": "text", "text": "The episode to label:"})
        for k in idx:
            side, wrist = frames.get(k)
            content.append({"type": "text", "text": f"step {frames.steps[k]}:"})
            content.append({"type": "image", "image": tile(side, wrist, frames.steps[k], self.tile_size)})
        content.append({"type": "text", "text": question + "\n\n" + ANSWER_FORMAT})
        if self.dry_run_dir is not None:
            os.makedirs(self.dry_run_dir, exist_ok=True)
            for k in idx:
                side, wrist = frames.get(k)
                tile(side, wrist, frames.steps[k], self.tile_size).save(
                    os.path.join(self.dry_run_dir, f"{tag}_step{frames.steps[k]:03d}.jpg"))
            json.dump({"system": SYSTEM, "question": question + "\n\n" + ANSWER_FORMAT,
                       "steps": [frames.steps[k] for k in idx]},
                      open(os.path.join(self.dry_run_dir, f"{tag}_request.json"), "w"), indent=1)
            return {"evidence": "dry run", "inserted_at_any_point": False, "first_inserted_step": -1,
                    "inserted_at_end": False, "confidence": "low"}
        import time

        for attempt in range(2):
            t0 = time.time()
            text, use = self.vlm.generate(SYSTEM, content)
            self.usage["seconds"] += time.time() - t0
            self.usage["requests"] += 1
            self.usage["input_tokens"] += use["input_tokens"]
            self.usage["output_tokens"] += use["output_tokens"]
            self.raw.append({"tag": tag, "attempt": attempt, "text": text})
            try:
                return parse_answer(text)
            except ValueError:
                self.usage["retries"] += 1
                content = content[:-1] + [{"type": "text", "text": question + "\n\nYour previous reply was not valid. "
                                           + ANSWER_FORMAT}]
        raise ValueError(f"[vlm] {tag}: no parseable answer after a retry; last reply {text[-300:]!r}")

    # ------------------------------------------------------------------ episode judgement
    def judge(self, frames: Frames) -> dict:
        n = len(frames.steps)
        idx = pick(n, self.n_frames)
        q = (f"These are {len(idx)} timesteps of one {frames.T}-step episode, the last one shown being the final state. "
             "Was the peg seated in the hole at any point? If so, at which of the shown steps first? Is it seated at "
             "the end?")
        out = self._ask(frames, idx, q, "coarse")
        out["coarse"] = dict(out)
        if self.refine and out["inserted_at_any_point"] and out["first_inserted_step"] >= 0:
            first_k = min(range(n), key=lambda k: abs(frames.steps[k] - out["first_inserted_step"]))
            pos = max(i for i, k in enumerate(idx) if k <= first_k) if any(k <= first_k for k in idx) else 0
            lo = idx[pos - 1] if pos > 0 else 0
            hi = idx[pos]
            dense = list(range(lo, hi + 1))
            dense = [dense[i] for i in pick(len(dense), self.refine_frames)]
            q2 = (f"These are consecutive timesteps of the same episode, just before and at the moment the peg first "
                  f"appeared seated (around step {out['first_inserted_step']}). At which shown step is the peg first "
                  f"seated in the hole? Answer inserted_at_any_point=false and -1 if it is not seated in any of them. "
                  f"Set inserted_at_end to whether it is seated in the last of these frames.")
            ref = self._ask(frames, dense, q2, "refine")
            out["refine"] = ref
            if ref["inserted_at_any_point"] and ref["first_inserted_step"] >= 0:
                out["first_inserted_step"] = ref["first_inserted_step"]
        return out

    def label(self, ep: dict) -> tuple[np.ndarray, np.ndarray]:
        frames = self.frames_fn(ep)
        out = self.judge(frames)
        T = int(ep["action"].shape[0]) if "action" in ep else frames.T
        success = np.zeros(T, dtype=np.uint8)
        if out["inserted_at_any_point"] and out["first_inserted_step"] >= 0:
            success[min(max(out["first_inserted_step"], 0), T - 1):] = 1
            if not out["inserted_at_end"]:
                pass  # the reward window is the first seated step onward either way (we cannot see when it left)
        reward = success.astype(np.float32) * self.success_reward
        if self.penalty_fn is not None:
            reward = reward + self.penalty_fn(ep).astype(np.float32)
        self.last = out
        return reward, success


def dataset_frames(ep_dir: str) -> Frames:
    """Frames from make_label_dataset.py output (ep_XXX/{side,wrist}_TTT.jpg + meta.json), cut at an early termination."""
    meta = json.load(open(os.path.join(ep_dir, "meta.json")))
    steps = [t for t in meta["frame_steps"] if meta["terminated_step"] < 0 or t <= meta["terminated_step"]]

    def get(k):
        t = steps[k]
        return (np.asarray(Image.open(os.path.join(ep_dir, f"side_{t:03d}.jpg")).convert("RGB")),
                np.asarray(Image.open(os.path.join(ep_dir, f"wrist_{t:03d}.jpg")).convert("RGB")))

    return Frames(steps=steps, get=get, T=meta["steps"])


def protocol_frames(ep: dict) -> Frames:
    """Frames from a protocol episode's own policy images (6 x H x W: side RGB then wrist RGB), every step."""
    img = ep["image"]
    T = int(ep["action"].shape[0])
    steps = list(range(1, T + 1))  # image[t] is the obs after t actions

    def get(k):
        im = img[steps[k]]
        return im[:3].transpose(1, 2, 0), im[3:6].transpose(1, 2, 0)

    return Frames(steps=steps, get=get, T=T)
