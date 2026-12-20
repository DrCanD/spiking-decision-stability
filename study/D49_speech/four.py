"""Check whole-history first-layer counts using an integer enclosure."""
from pathlib import Path
from fractions import Fraction
import json
import sys
import time
import replay
import numpy as np
import torch
from design import HERE, MODELS, N, sha

Q = 1 << 48  # The sum of 400 such integers fits in int64.

def certified(pieces, lower, record):
    """Enclose the exact binary64 mass, or sum ambiguous cells as fractions."""
    width = len(pieces)*100
    lo = lower.numpy()
    count = (lo + Q//2) // Q
    distance = np.abs(lo - count*Q)
    gap = Q//2 - distance - width
    record["min_clearance_units"] = min(record["min_clearance_units"],int(gap.min()))
    record["integer_checks"] += count.size
    for a,j in np.argwhere(gap <= 0):
        mass = sum(Fraction(float(v)) for p in pieces for v in p[a,:,j])
        count[a,j] = int(mass + Fraction(1,2))
        record["exact_fallbacks"] += 1
        # A tied half-integer would require an explicit indicator audit.
        assert abs(count[a,j]-mass) < Fraction(1,2)
    return torch.from_numpy(count)

def measurement(model, inputs, record):
    n = len(inputs[0])
    center = torch.full((n,1024),.5,dtype=torch.float64)
    phase = center
    total = torch.zeros_like(center)
    units = torch.zeros_like(center,dtype=torch.int64)
    pieces = []
    for j,x in enumerate(inputs):
        p = model.op(replay.tensor(x),0)
        pieces.append(p)
        assert float(p.amin()) >= 0 and float(p.amax()) <= 1
        u = (p*Q).to(torch.int64).sum(1)
        units += u
        spikes, phase = model.counts(p, phase, terminal=True)
        count = spikes.sum(1)
        if j == 3:
            y,_ = model.counts(p,center)
            reset = y.sum(1)
            assert torch.equal(reset,certified([p],u,record))
            with_reset = total + reset
        total = total + count
        assert torch.equal(total,certified(pieces,units,record))
    mass = torch.cat(pieces,1).sum(1)
    # The dyadic enclosure is independent of the floating-point reduction.
    assert float((mass - units.double()/Q).abs().amax()) < 2e-11
    carry_err = (total - mass).abs()
    reset_err = (with_reset - mass).abs()
    assert float(carry_err.amax()) <= .5 and float(reset_err.amax()) <= 1
    record["max_carry_error"] = max(record["max_carry_error"],float(carry_err.amax()))
    record["max_reset_error"] = max(record["max_reset_error"],float(reset_err.amax()))
    # A non-nearest integer exceeds half an event for a non-tied sum.
    assert torch.equal(with_reset != total, reset_err > .5)
    term_mass = p.sum(1)
    e0 = torch.stack((carry_err,(carry_err > .5).double(),(count - term_mass).abs()))
    e1 = torch.stack((reset_err,(reset_err > .5).double(),(reset - term_mass).abs()))
    selected = ((e1-e0) @ model.first.T + e0.sum(2,keepdim=True)) / 1024.
    return selected.permute(2,1,0).numpy()

def run(base, validfile, out):
    if not __debug__:
        raise RuntimeError("Enable assertions")
    start = time.perf_counter()
    rerun = out/"four"
    rerun.mkdir(exist_ok=False)
    packs,target,valid,rows,_,audit = replay.design(base,validfile,rerun)
    old = json.loads((out/"audit.json").read_bytes())
    for key in ("models","triple_digest","panel_hash","valid_hash","hashes"):
        assert audit[key] == old[key]
    results = dict(source_hash=sha(HERE/"four.py"), plan_hash=sha(HERE/"supplement.md"),
                   scale=Q, first_utc=replay.now(), networks=[])
    for i, (pack,mm) in enumerate(packs):
        seed = MODELS[i]
        record = dict(seed=seed, integer_checks=0,exact_fallbacks=0,min_clearance_units=Q,
                      max_carry_error=0.,max_reset_error=0.)
        model = replay.Model(pack,mm)
        raw = np.load(out/f"raw_{seed}.npz")
        assert np.array_equal(raw["rev"],model.rev)
        errors = np.empty((57,N,3))
        for a in range(0,N,replay.BATCH):
            s = slice(a,min(a+replay.BATCH,N))
            inputs = [valid[rows[s,j]] for j in range(3)] + [target[s]]
            errors[:,s] = measurement(model,inputs,record)
        record["max_terminal_diff"] = float(abs(raw["err"][:,:,1]-errors[:,:,2]).max())
        assert record["max_terminal_diff"] < 1e-11
        assert record["integer_checks"] == 5*N*1024
        np.save(rerun/f"four_{seed}.npy", errors[:,:,:2])
        results["networks"].append(record)
        print("FOUR",record,flush=True)
        del model
    results.update(seconds=time.perf_counter()-start, last_utc=replay.now())
    replay.dump(rerun/"audit_four.json",results)

if __name__ == "__main__":
    run(*(Path(arg).resolve() for arg in sys.argv[1:]))
