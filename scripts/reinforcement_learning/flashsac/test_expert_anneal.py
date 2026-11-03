"""Unit tests for the FlashSACDemo expert-share anneal (expert_ratio -> expert_ratio_final over iterations
[expert_anneal_start, expert_anneal_end]). The real FlashSACDemo.__init__/current_expert_ratio/_sample_batch run; only
FlashSAC.__init__, the replay buffer and the expert buffer are stubs. Each property test has a mutant that must fail.

usage (inside the SIF): python test_expert_anneal.py
"""

import inspect
import textwrap

import torch

import uwlab_rl.flashsac.demo_mixing as dm
from rsl_rl_flashsac.algorithms import FlashSAC
from uwlab_rl.flashsac import FlashSACDemo

B, UPI = 1024, 16  # mini-batch size, updates per iteration


class OnlineRB:
    _sample_batch_size = B
    _device = "cpu"
    _store_groups = {"state"}

    def sample(self):
        return {"tag": torch.zeros(B), "action": torch.randn(B, 7)}


class FakeExpertBuffer:
    def __init__(self, *a, **k):
        self.size, self.metadata, self.calls = 1000, {"success_rate": 1.0}, []

    def sample(self, n):
        self.calls.append(n)
        return {"tag": torch.ones(n), "action": torch.randn(n, 7)}


def _base_init(self, *a, **k):
    self.replay_buffer, self.symmetry, self.n_steps, self.gamma = OnlineRB(), None, 3, 0.99
    self.gpu_global_rank, self.gpu_world_size = 0, 1
    self.num_learning_epochs, self.num_mini_batches, self.update_step = 1, UPI, 0


FlashSAC.__init__ = _base_init
dm.ExpertBuffer = FakeExpertBuffer


def make(**kw):
    return FlashSACDemo(expert_buffer_path="x.pt", **kw)


def batch_at(alg, it):
    alg.update_step = int(it * UPI)
    b = alg._sample_batch()
    return int(b["tag"].sum()), b["tag"].numel()


def t_schedule():
    alg = make(expert_ratio=0.25, expert_ratio_final=0.05, expert_anneal_start=1000, expert_anneal_end=6000)
    for it, want in [(0, 0.25), (999, 0.25), (1000, 0.25), (3500, 0.15), (6000, 0.05), (20000, 0.05)]:
        alg.update_step = it * UPI
        got = alg.current_expert_ratio()
        assert abs(got - want) < 1e-9, f"iteration {it}: ratio {got} != {want}"


def t_batch_composition():
    alg = make(expert_ratio=0.25, expert_ratio_final=0.05, expert_anneal_start=1000, expert_anneal_end=6000)
    for it, want in [(0, 256), (3500, 154), (6000, 51), (9000, 51)]:
        n_exp, n = batch_at(alg, it)
        assert n == B, f"iteration {it}: batch size {n} != {B}"
        assert n_exp == want, f"iteration {it}: {n_exp} expert rows != {want}"


def t_final_zero_skips_expert():
    alg = make(expert_ratio=0.25, expert_ratio_final=0.0, expert_anneal_start=0, expert_anneal_end=4000)
    n_exp, n = batch_at(alg, 4000)
    assert (n_exp, n) == (0, B), f"final 0: {n_exp} expert rows / {n}"
    assert 0 not in alg.expert_buffer.calls, "expert buffer sampled with n=0"
    assert alg.expert_buffer is not None, "expert buffer dropped"


def t_no_anneal_constant():
    alg = make(expert_ratio=0.05)
    for it in (0, 5000, 50000):
        n_exp, _ = batch_at(alg, it)
        assert n_exp == round(0.05 * B), f"no anneal, iteration {it}: {n_exp} expert rows"


def t_step_anneal():
    alg = make(expert_ratio=0.25, expert_ratio_final=0.05, expert_anneal_start=3000, expert_anneal_end=3000)
    assert batch_at(alg, 2999)[0] == 256 and batch_at(alg, 3000)[0] == 51, "start == end should be a step change"


def t_resume_uses_update_step():
    a, b = (make(expert_ratio=0.25, expert_ratio_final=0.05, expert_anneal_start=1000, expert_anneal_end=6000) for _ in range(2))
    a.update_step = 3500 * UPI
    b.update_step = a.update_step  # FlashSAC.save/load carry update_step
    assert a.current_expert_ratio() == b.current_expert_ratio()
    assert "update_step" in inspect.getsource(FlashSAC.save) and "update_step" in inspect.getsource(FlashSAC.load)


def mutant(cls, name, old, new):
    src = textwrap.dedent(inspect.getsource(getattr(cls, name)))
    assert old in src, f"mutant anchor missing in {name}: {old}"
    ns = {}
    exec(compile(src.replace(old, new, 1), f"<mutant {name}>", "exec"), dm.__dict__, ns)
    orig = getattr(cls, name)
    setattr(cls, name, ns[name])
    return lambda: setattr(cls, name, orig)


TESTS = [
    ("schedule values", t_schedule),
    ("mini-batch composition", t_batch_composition),
    ("final 0 skips the expert buffer", t_final_zero_skips_expert),
    ("no anneal = constant share", t_no_anneal_constant),
    ("start == end is a step", t_step_anneal),
    ("resume-safe (update_step)", t_resume_uses_update_step),
]
MUTANTS = [
    ("share fixed at init", "_sample_batch",
     "self.num_expert = int(round(self.current_expert_ratio() * self.replay_buffer._sample_batch_size))", "pass",
     t_batch_composition),
    ("iterations counted in update steps", "current_expert_ratio",
     "self.update_step / (self.num_learning_epochs * self.num_mini_batches)", "self.update_step", t_schedule),
    ("anneal reversed", "current_expert_ratio", "* frac", "* (1 - frac)", t_schedule),
    ("no zero guard", "_sample_batch", "if self.num_expert == 0:", "if False:", t_final_zero_skips_expert),
]

if __name__ == "__main__":
    fails = 0
    for name, fn in TESTS:
        try:
            fn(); print(f"PASS {name}")
        except AssertionError as e:
            fails += 1; print(f"FAIL {name}: {e}")
    for name, meth, old, new, fn in MUTANTS:
        undo = mutant(FlashSACDemo, meth, old, new)
        try:
            fn(); fails += 1; print(f"FAIL mutant survived: {name}")
        except AssertionError as e:
            print(f"PASS mutant killed: {name} ({e})")
        finally:
            undo()
    print("ALL PASS" if fails == 0 else f"{fails} FAILURES")
