"""Unit tests for expert envs (uwlab_rl.flashsac: FlashSACDemo/FlashSACRGB expert substitution) and RollingMean.

The real FlashSACDemo.act/act_random, FlashSACRGB.act/act_random/process_env_step and FlashSAC.act_random /
process_env_step run; only FlashSAC.act (the noisy actor forward), the encoder, the replay buffer and the expert
network are stubs. Each property test has a mutant that must fail.

usage (inside the SIF): python test_expert_envs.py <path to mdp/success_guided_sampler.py>
"""

import importlib.util
import sys
import types

import torch
from tensordict import TensorDict

import rsl_rl_flashsac.algorithms.flash_sac as fs_mod
from rsl_rl_flashsac.algorithms import FlashSAC
from uwlab_rl.flashsac import FlashSACDemo, FlashSACRGB
from uwlab_rl.flashsac import expert_envs
from uwlab_rl.flashsac.expert_envs import to_policy_space

N, A, D_EXP = 64, 7, 11
EXPERT_IDS = torch.arange(0, N, 20)  # every 20th env, as expert_env_every=20
SCALE = torch.tensor([20.0, 20.0, 20.0, 27.9, 27.9, 27.9, 1.0])
BIAS = torch.tensor([0.5, -0.3, 0.0, 1.0, 0.0, -2.0, 0.0])  # nonzero bias so a missing bias term is caught
W = torch.randn(D_EXP, A, generator=torch.Generator().manual_seed(0)) * 15.0  # some outputs exceed the bounds


class Expert:
    """Deterministic linear expert in env units; records what it was called with."""

    def __init__(self):
        self.calls = []

    def __call__(self, td):
        self.calls.append((sorted(td.keys()), td.batch_size[0]))
        return td["policy"] @ W


def make_obs(seed=1):
    g = torch.Generator().manual_seed(seed)
    return TensorDict({
        "policy": torch.randn(N, D_EXP, generator=g),
        "image": torch.randint(0, 255, (N, 6, 8, 8), generator=g, dtype=torch.uint8),
        "vision_state": torch.randn(N, 5, generator=g),
    }, batch_size=[N])


def fake_base_act(self, obs):
    """Stand-in for FlashSAC.act: noisy tanh actions; records them like the real one."""
    actions = torch.tanh(torch.randn(obs.batch_size[0], A))
    self._base_actions = actions.clone()
    self._last_obs, self._last_actions = obs, actions
    return actions


class FakeRB:
    def __init__(self):
        self.added = []

    def add(self, d):
        self.added.append({k: (v.clone() if torch.is_tensor(v) else v) for k, v in d.items()})


def new_alg(cls, expert=True):
    alg = object.__new__(cls)
    torch.nn.Module.__init__(alg) if isinstance(alg, torch.nn.Module) else None
    alg.device = "cpu"
    alg.actor = types.SimpleNamespace(output_dim=A, reset=lambda dones: None, last_action_std=None)
    alg.expert_obs_group = "policy"
    alg.expert_policy = alg.expert_env_ids = None
    alg._last_obs = alg._last_actions = None
    alg.reward_normalizer = None
    alg.replay_buffer = FakeRB()
    if cls is FlashSACRGB:
        alg.image_group, alg.state_group = "image", "vision_state"
        alg.encoder = lambda img, st: torch.cat([img.flatten(1)[:, :3], st], dim=-1)
    if expert:
        alg.set_expert_envs(Expert(), EXPERT_IDS, SCALE, BIAS)
    return alg


def expected_expert_actions(obs):
    return to_policy_space(obs["policy"][EXPERT_IDS] @ W, SCALE, BIAS)


def check(name, fn):
    try:
        fn()
        print(f"PASS {name}")
        return True
    except AssertionError as e:
        print(f"FAIL {name}: {e}")
        return False


# ---- properties -------------------------------------------------------------------------------------------------
def t_inverse_of_wrapper_map():
    """Executed env action (wrapper: bias + scale * clamp(a)) == expert action, clipped to the bounds."""
    e = torch.randn(1000, A) * SCALE * 1.5 + BIAS
    a = to_policy_space(e, SCALE, BIAS)
    executed = BIAS + SCALE * a.clamp(-1, 1)
    inside = ((e - BIAS).abs() <= SCALE).all(-1)
    assert inside.any() and (~inside).any(), "test must cover in- and out-of-bound actions"
    assert torch.allclose(executed[inside], e[inside], atol=1e-4), "in-bound expert action not reproduced"
    assert torch.allclose(executed, torch.max(torch.min(e, BIAS + SCALE), BIAS - SCALE), atol=1e-4), "not clipped"


def rows_check(cls, method):
    def f():
        alg, obs = new_alg(cls), make_obs()
        torch.manual_seed(3)
        out = getattr(alg, method)(obs)
        mask = torch.zeros(N, dtype=torch.bool)
        mask[EXPERT_IDS] = True
        assert torch.equal(out[mask], expected_expert_actions(obs)), "expert rows != expert actions"
        if method == "act":
            assert torch.equal(out[~mask], alg._base_actions[~mask]), "policy rows changed"
        else:  # act_random: policy rows are the base class's uniform draw
            torch.manual_seed(3)
            ref = torch.empty((N, A)).uniform_(-1.0, 1.0)
            assert torch.equal(out[~mask], ref[~mask]), "policy rows changed"
        assert alg._last_actions is out or torch.equal(alg._last_actions, out), "_last_actions != returned actions"
        assert alg._last_obs is obs, "_last_obs is not the raw obs"
        calls = alg.expert_policy.calls
        assert len(calls) == 1, f"expert called {len(calls)} times (want exactly 1)"
        assert calls[0] == (["policy"], len(EXPERT_IDS)), f"expert saw {calls[0]}, want only the policy group of the expert rows"
    return f


def t_noop_without_expert_or_group():
    alg, obs = new_alg(FlashSACDemo, expert=False), make_obs()
    out = alg.act(obs)
    assert torch.equal(out, alg._base_actions), "no expert attached but actions changed"
    alg2 = new_alg(FlashSACDemo)
    feat = TensorDict({"feature": torch.randn(N, 4)}, batch_size=[N])
    out2 = alg2.act(feat)
    assert torch.equal(out2, alg2._base_actions) and not alg2.expert_policy.calls, "obs without the group changed"


def t_deterministic_noise_free():
    alg = new_alg(FlashSACRGB)
    obs = make_obs()
    torch.manual_seed(10)
    a1 = alg.act(obs).clone()
    torch.manual_seed(11)
    a2 = alg.act(obs).clone()
    mask = torch.zeros(N, dtype=torch.bool)
    mask[EXPERT_IDS] = True
    assert torch.equal(a1[mask], a2[mask]), "expert rows depend on the exploration noise"
    assert not torch.equal(a1[~mask], a2[~mask]), "sanity: policy rows should differ across noise seeds"


def t_replay_stores_executed():
    """Through the real FlashSACRGB/FlashSAC.process_env_step: the stored action rows are the executed ones."""
    alg, obs = new_alg(FlashSACRGB), make_obs()
    out = alg.act(obs)
    next_obs = make_obs(2)
    alg.process_env_step(next_obs, torch.zeros(N), torch.zeros(N), {})
    stored = alg.replay_buffer.added[-1]["action"]
    assert torch.equal(stored, out), "stored actions != executed actions"
    assert torch.equal(stored[EXPERT_IDS], expected_expert_actions(obs)), "stored expert rows != expert actions"
    assert alg.replay_buffer.added[-1]["observation"] is obs, "stored obs are not the raw obs"


def t_rolling_mean(sgs):
    def f():
        g = torch.Generator().manual_seed(5)
        for window in (1, 7, 64):
            rm, hist = sgs.RollingMean(window), []
            for _ in range(60):
                v = (torch.rand(int(torch.randint(0, 3 * window + 2, (1,), generator=g)), generator=g) < 0.3).float()
                rm.push(v)
                hist += v.tolist()
                want = sum(hist[-window:]) / len(hist[-window:]) if hist else None
                got = rm.mean()
                assert (got is None) == (want is None), "empty-window mismatch"
                if want is not None:
                    assert abs(got - want) < 1e-6, f"window {window}: {got} != {want}"
    return f


# ---- mutants (each must make its test fail) -------------------------------------------------------------------
def with_patch(obj, name, value, fn):
    old = getattr(obj, name)
    setattr(obj, name, value)
    try:
        return fn()
    finally:
        setattr(obj, name, old)


def mutant_wrapper_substitution(self, obs, actions):
    """Swap the executed actions but leave _last_actions (what a VecEnv wrapper override would do)."""
    if self.expert_policy is None or self.expert_obs_group not in obs.keys():
        return actions
    actions = actions.clone()
    actions[self.expert_env_ids] = to_policy_space(self.expert_policy(obs.select("policy")[self.expert_env_ids]),
                                                   self.expert_action_scale, self.expert_action_bias)
    return actions


def mutant_no_bias(env_actions, scale, bias):
    return (env_actions / scale).clamp(-1.0, 1.0)


def mutant_rgb_act(self, obs):  # FlashSACRGB.act without its explicit expert application
    with torch.no_grad():
        feature = self._encode(obs, self.encoder)
    actions = FlashSACDemo.act(self, self._feature_td(feature))
    self._last_obs = obs
    return actions


def mutant_rolling(self, values):  # never wraps: always writes from slot 0
    values = values.flatten().to(self.ring)
    k = min(values.numel(), self.ring.numel())
    self.ring[:k] = values[:k]
    self.filled = max(self.filled, k)


if __name__ == "__main__":
    spec = importlib.util.spec_from_file_location("sgs_mod", sys.argv[1])
    sgs = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(sgs)
    fs_mod.FlashSAC.act = fake_base_act  # FlashSACDemo.act -> super().act
    ok = True
    tests = [
        ("inverse of the wrapper's action map", t_inverse_of_wrapper_map),
        ("FlashSACDemo.act: only expert rows replaced", rows_check(FlashSACDemo, "act")),
        ("FlashSACDemo.act_random: only expert rows replaced", rows_check(FlashSACDemo, "act_random")),
        ("FlashSACRGB.act: only expert rows replaced, expert called once", rows_check(FlashSACRGB, "act")),
        ("FlashSACRGB.act_random: only expert rows replaced, expert called once", rows_check(FlashSACRGB, "act_random")),
        ("no-op without expert / without the obs group", t_noop_without_expert_or_group),
        ("expert rows deterministic, independent of exploration noise", t_deterministic_noise_free),
        ("replay stores the executed actions (real process_env_step)", t_replay_stores_executed),
        ("RollingMean == brute-force mean of the last window", t_rolling_mean(sgs)),
    ]
    for name, fn in tests:
        ok &= check(name, fn)

    mutants = [
        ("wrapper-style substitution (stale _last_actions)", lambda: with_patch(
            FlashSACDemo, "_apply_expert_envs", mutant_wrapper_substitution, t_replay_stores_executed)),
        ("inverse without the bias", lambda: with_patch(
            expert_envs, "to_policy_space", mutant_no_bias, rows_check(FlashSACDemo, "act"))),
        ("expert applied to the wrong env rows", lambda: with_patch(
            FlashSACDemo, "set_expert_envs",
            lambda self, p, ids, s, b: orig_set(self, p, (ids + 1) % N, s, b), rows_check(FlashSACDemo, "act"))),
        ("FlashSACRGB.act without its expert application", lambda: with_patch(
            FlashSACRGB, "act", mutant_rgb_act, rows_check(FlashSACRGB, "act"))),
        ("RollingMean that never wraps", lambda: with_patch(sgs.RollingMean, "push", mutant_rolling, t_rolling_mean(sgs))),
    ]
    orig_set = FlashSACDemo.set_expert_envs
    for name, fn in mutants:
        try:
            fn()
            print(f"MUTANT SURVIVED {name}")
            ok = False
        except AssertionError as e:
            print(f"mutant caught   {name}: {e}")
    print("ALL PASS" if ok else "SOME FAILED")
    sys.exit(0 if ok else 1)
