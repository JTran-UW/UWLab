"""Unit tests for mdp/visited_states.py (VisitedStateBuffer), pure torch. Every leaf of a fake scene state encodes the
state's unique id, so a sampled state proves all of its leaves came from the same snapshot. Mutants must fail.

usage: python test_visited_states.py <path to mdp/visited_states.py>
"""
import importlib.util
import sys

import torch

spec = importlib.util.spec_from_file_location("vs", sys.argv[1])
vs = importlib.util.module_from_spec(spec)
spec.loader.exec_module(vs)
J = 12  # robot joints


def fake_state(ids: torch.Tensor) -> dict:
    """A get_state-like tree whose every leaf value is a function of the state id (row-aligned check)."""
    f = ids.float()[:, None]
    return {
        "articulation": {"robot": {
            "root_pose": f.repeat(1, 7) + torch.arange(7) * 0.1, "root_velocity": f.repeat(1, 6) * 2,
            "joint_position": f.repeat(1, J) * 3, "joint_velocity": f.repeat(1, J) * 4}},
        "rigid_object": {
            "insertive_object": {"root_pose": f.repeat(1, 7) * 5, "root_velocity": f.repeat(1, 6) * 6},
            "receptive_object": {"root_pose": f.repeat(1, 7) * 7, "root_velocity": f.repeat(1, 6) * 8}},
    }


def ids_of(tree: dict) -> torch.Tensor:
    """Recover the id from every leaf; assert all leaves agree row by row."""
    ids = tree["articulation"]["robot"]["root_velocity"][:, 0] / 2
    checks = {
        ("articulation", "robot", "root_pose"): (tree["articulation"]["robot"]["root_pose"] - torch.arange(7) * 0.1)[:, 3],
        ("articulation", "robot", "joint_position"): tree["articulation"]["robot"]["joint_position"][:, -1] / 3,
        ("articulation", "robot", "joint_velocity"): tree["articulation"]["robot"]["joint_velocity"][:, 5] / 4,
        ("rigid_object", "insertive_object", "root_pose"): tree["rigid_object"]["insertive_object"]["root_pose"][:, 6] / 5,
        ("rigid_object", "insertive_object", "root_velocity"): tree["rigid_object"]["insertive_object"]["root_velocity"][:, 2] / 6,
        ("rigid_object", "receptive_object", "root_pose"): tree["rigid_object"]["receptive_object"]["root_pose"][:, 0] / 7,
        ("rigid_object", "receptive_object", "root_velocity"): tree["rigid_object"]["receptive_object"]["root_velocity"][:, 4] / 8,
    }
    for path, v in checks.items():
        assert torch.allclose(v, ids, atol=1e-4), f"leaf {path} misaligned with the others"
    return ids.round().long()


def check(name, fn):
    try:
        fn()
        print(f"PASS {name}")
        return True
    except AssertionError as e:
        print(f"FAIL {name}: {e}")
        return False


def t_roundtrip_and_layout():
    buf = vs.VisitedStateBuffer(50, fake_state(torch.arange(3)), "cpu")
    assert [p[-1] for p in buf.paths] == ["root_pose", "root_velocity", "joint_position", "joint_velocity",
                                          "root_pose", "root_velocity", "root_pose", "root_velocity"], buf.paths
    ids = torch.arange(100, 110)
    mask = torch.tensor([1, 0, 1, 1, 0, 0, 1, 0, 1, 1], dtype=torch.bool)
    n = buf.push(fake_state(ids), mask, env_ids=ids + 1000, steps=ids % 7)
    assert n == int(mask.sum()) and buf.filled == n
    got = buf.at(torch.arange(buf.filled))
    assert torch.equal(ids_of(got), ids[mask]), "stored rows != masked rows in order"
    assert torch.equal(buf.src_env[: n], ids[mask] + 1000) and torch.equal(buf.src_step[: n], ids[mask] % 7), "metadata"
    for path in buf.paths:  # exact values, not just ids
        assert torch.equal(vs.get_path(got, path), vs.get_path(fake_state(ids[mask]), path)), f"value mismatch at {path}"


def t_ring_keeps_newest():
    g = torch.Generator().manual_seed(0)
    for cap in (1, 7, 64):
        buf, hist, nxt = vs.VisitedStateBuffer(cap, fake_state(torch.arange(2)), "cpu"), [], 0
        for _ in range(80):
            k = int(torch.randint(0, 3 * cap + 3, (1,), generator=g))
            ids = torch.arange(nxt, nxt + k)
            nxt += k
            mask = torch.rand(k, generator=g) < 0.7
            buf.push(fake_state(ids), mask, env_ids=ids, steps=ids)
            hist += ids[mask].tolist()
            want = set(hist[-cap:])
            got = set(ids_of(buf.at(torch.arange(buf.filled))).tolist())
            assert buf.filled == min(len(hist), cap), f"cap {cap}: filled {buf.filled} != {min(len(hist), cap)}"
            assert got == want, f"cap {cap}: ring holds {sorted(got)[:5]}.. not the newest {sorted(want)[:5]}.."


def t_sample_uniform_over_filled():
    buf = vs.VisitedStateBuffer(1000, fake_state(torch.arange(2)), "cpu")
    ids = torch.arange(200)
    buf.push(fake_state(ids), torch.ones(200, dtype=torch.bool), env_ids=ids, steps=ids)
    tree, idx = buf.sample(200_000, generator=torch.Generator().manual_seed(1))
    got = ids_of(tree)
    assert torch.equal(got, idx), "sampled states != the states at the sampled slots"
    assert int(idx.max()) < 200, "sampled an unfilled slot"
    counts = torch.bincount(got, minlength=200).float()
    chi2 = (((counts - 1000.0) ** 2) / 1000.0).sum().item()  # 199 dof: mean 199, sd ~20
    assert chi2 < 199 + 6 * 20, f"not uniform: chi2 {chi2:.0f}"


# ---- mutants ---------------------------------------------------------------------------------------------------
def mutant_push_no_wrap(self, state, mask, env_ids, steps):  # writes from slot 0 every time
    rows = mask.nonzero().flatten()[: self.capacity]
    n = rows.numel()
    for path, b in zip(self.paths, self.storage):
        b[:n] = vs.get_path(state, path)[rows].to(b)
    self.filled = max(self.filled, n)
    return n


def mutant_sample_full_capacity(self, n, generator=None):
    idx = torch.randint(0, self.capacity, (n,), generator=generator)
    return self.at(idx), idx


def mutant_at_misaligned(self, idx):  # every leaf after the first uses a shifted slot
    return vs.build_tree(self.paths, [b[(idx + (i > 0)) % self.capacity] for i, b in enumerate(self.storage)])


if __name__ == "__main__":
    ok = True
    for name, fn in [("round trip, layout, mask, metadata", t_roundtrip_and_layout),
                     ("ring keeps exactly the newest capacity states (incl. pushes > capacity)", t_ring_keeps_newest),
                     ("uniform sampling over filled slots only, leaves aligned", t_sample_uniform_over_filled)]:
        ok &= check(name, fn)
    C = vs.VisitedStateBuffer
    for name, attr, mut, test in [("ring that never wraps", "push", mutant_push_no_wrap, t_ring_keeps_newest),
                                  ("sampling over unfilled slots", "sample", mutant_sample_full_capacity, t_sample_uniform_over_filled),
                                  ("leaves read from different slots", "at", mutant_at_misaligned, t_roundtrip_and_layout)]:
        orig = getattr(C, attr)
        setattr(C, attr, mut)
        try:
            test()
            print(f"MUTANT SURVIVED {name}")
            ok = False
        except AssertionError as e:
            print(f"mutant caught   {name}: {e}")
        finally:
            setattr(C, attr, orig)
    print("ALL PASS" if ok else "SOME FAILED")
    sys.exit(0 if ok else 1)
