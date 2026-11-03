"""Multi-GPU SGS pooling (OutcomeQueue + gather_ragged) on 4 gloo CPU ranks: every rank's sampler must equal a
single-process sampler fed all ranks' outcomes in rank order. Negative controls (local-only, reversed rank order)
must fail.

usage: python test_sgs_distributed.py <path to mdp/success_guided_sampler.py>
"""

import importlib.util
import os
import sys
import tempfile

import torch
import torch.distributed as dist
import torch.multiprocessing as mp

WS, S, H, ROUNDS = 4, 20, 3, 12


def load(path):
    spec = importlib.util.spec_from_file_location("sgs_mod", path)
    m = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(m)
    return m


def batch(q, k):
    """rank q's outcomes in round k (deterministic, often empty; round 5 empty everywhere)."""
    g = torch.Generator().manual_seed(1000 * k + q)
    n = 0 if k == 5 or (k + q) % 3 == 0 else int(torch.randint(1, 30, (1,), generator=g))
    return torch.randint(0, S, (n,), generator=g), torch.rand(n, generator=g) < 0.4


def worker(rank, path, init, mode, result):
    m = load(path)
    dist.init_process_group("gloo", init_method=init, rank=rank, world_size=WS)
    if mode == "local":
        m.gather_ragged = lambda x: x
    elif mode == "reversed":
        orig = m.gather_ragged

        def rev(x):
            n = torch.tensor([x.numel()])
            ns = [torch.zeros_like(n) for _ in range(WS)]
            dist.all_gather(ns, n)
            out = orig(x)
            parts = torch.split(out, [int(t) for t in ns])
            return torch.cat(parts[::-1])

        m.gather_ragged = rev
    sampler, queue = m.SuccessGuidedSampler(S, history=H), m.OutcomeQueue("cpu")
    ref = m.SuccessGuidedSampler(S, history=H)
    assert m.distributed_world() == WS
    for k in range(ROUNDS):
        ids, out = batch(rank, k)
        h = ids.numel() // 2
        queue.push(ids[:h], out[:h])  # two pushes per round, as across several reset steps
        queue.push(ids[h:], out[h:])
        pid, pout = queue.flush()
        if pid.numel():
            sampler.update(pid, pout)
        allb = [batch(q, k) for q in range(WS)]
        rid, rout = torch.cat([b[0] for b in allb]), torch.cat([b[1] for b in allb])
        if rid.numel():
            ref.update(rid, rout)
    ok = torch.equal(sampler.outcomes, ref.outcomes) and torch.equal(sampler.count, ref.count)
    result[rank] = int(ok)
    dist.destroy_process_group()


def run(path, mode):
    with tempfile.TemporaryDirectory() as d:
        result = mp.Manager().dict()
        mp.spawn(worker, args=(path, f"file://{os.path.join(d, 'pg')}", mode, result), nprocs=WS, join=True)
        return [result[r] for r in range(WS)]


if __name__ == "__main__":
    path = sys.argv[1]
    res = {mode: run(path, mode) for mode in ("pooled", "local", "reversed")}
    for mode, r in res.items():
        print(f"{mode:9s} per-rank match: {r}")
    assert all(res["pooled"]), "pooled samplers must match the single-process reference on every rank"
    assert not all(res["local"]), "negative control (local-only) unexpectedly matched"
    assert not all(res["reversed"]), "negative control (reversed rank order) unexpectedly matched"
    print("PASS: pooled == reference on all 4 ranks; both negative controls fail")
