"""Private CPU replay for the frozen D49 SSC design. Run with python -B."""
import os
for key in ("OMP_NUM_THREADS", "MKL_NUM_THREADS", "OPENBLAS_NUM_THREADS"):
    os.environ[key] = "4"
os.environ["CUDA_VISIBLE_DEVICES"] = ""
import sys
import time
import json
from datetime import datetime, timezone
from fractions import Fraction
from pathlib import Path
import numpy as np
import torch
import torch.nn.functional as fn
from design import (N, HERE, MODELS, SEEDS, D48, START_HASHES, sha, digest,
                    ranking, masks, anchors)

torch.set_num_threads(4)
torch.set_num_interop_threads(1)
torch.set_grad_enabled(False)
BATCH = 16

def now():
    return datetime.now(timezone.utc).isoformat()

def dump(path, obj):
    path.write_bytes((json.dumps(obj, indent=2)+"\n").encode())

def tensor(x):
    return torch.as_tensor(x, device="cpu", dtype=torch.float64)

def design(base, validfile, out):
    d = base / "D32/ssc"
    old = base / "D48_sequences/release"
    frozen = d / "frozen.json"
    assert sha(frozen) == "09b6dd953fc8dc479c31067337d07235ef974779f84331b711fa3de6de6aec42"
    ref = json.loads(frozen.read_bytes())
    meta = base.parent / "03_Deneyler/D11B_Yuksek_Dogruluk/ssc_kisi_kayitlari.npz"
    for f in (validfile, meta, d/"panel.npz"):
        assert sha(f) == ref[f.name]
    assert sha(old/"triples.npz") == "190f950633a2a593714a63b3de47ca997eea2eaf9f2d21c12cb24b6780500e4c"
    oldpanel = np.load(old/"triples.npz")["changed"]
    panel = dict(np.load(d / "panel.npz"))
    info = np.load(meta)
    cal, test = info["cal_speaker"], info["test_speaker"]
    assert len(np.unique(test[panel["test_id"]])) == N
    blocked = np.unique(cal[panel["val_id"]])
    eligible = np.setdiff1d(np.unique(cal), np.union1d(blocked, test))
    assert len(eligible) == 192 and len(blocked) == 64 and not np.intersect1d(cal, test).size
    rng = np.random.default_rng(480033)
    rows = np.array([[rng.choice(np.flatnonzero(cal == s)) for s in
                      rng.choice(eligible, 3, replace=False)] for _ in range(N)], dtype="<i8")
    assert digest(rows) == D48
    valid = np.load(validfile, mmap_mode="r")
    assert np.array_equal(valid[panel["val_id"]], panel["val"])
    designs = []
    packs = []
    labels = None
    for i, seed in enumerate(MODELS):
        path = d/f"SSC_{seed}.npz"
        states = d/f"main/SSC_{seed}/starts.npy"
        assert sha(path) == ref[path.name] and sha(states) == START_HASHES[i]
        pack = dict(np.load(path))
        assert np.array_equal(pack["id"], panel["test_id"])
        if labels is None:
            labels = pack["labels"]
        assert np.array_equal(labels, pack["labels"])
        order = ranking(pack, np.load(states))
        mm = masks(order)
        designs.append(dict(seed=seed, model_hash=ref[path.name],
                            starts_hash=START_HASHES[i], masks_hash=digest(mm),
                            order_hash=digest(order.astype("<i8"))))
        packs.append((pack, mm))
        np.save(out/f"order_{seed}.npy", order)
    audit = dict(frozen_utc=now(), hashes={s:sha(HERE/s) for s in
                 ("replay.py","design.py","protocol.md")}, models=designs, triple_digest=D48,
                 panel_hash=ref["panel.npz"], valid_hash=ref[validfile.name],
                 d48b_hash=sha(old/"triples.npz"), torch=str(torch.__version__),
                 numpy=np.__version__, python=sys.version.split()[0], batch=BATCH,
                 threads=torch.get_num_threads(), mask_seeds=SEEDS)
    dump(out/"design.json", audit)
    print("FROZEN", now(), digest(rows), flush=True)
    return packs, panel["test"], valid, rows, oldpanel, audit

def branch(mm, idx, j=0):
    groups = {}
    for i in idx:
        groups.setdefault(mm[i,j].tobytes(), []).append(i)
    return [(torch.from_numpy(mm[ii[0],j]), ii if j==5 else branch(mm,ii,j+1))
            for ii in groups.values()]

class Model:
    def __init__(self, pack, mm):
        lag = torch.arange(100)[:,None] - torch.arange(100)
        self.layers = []
        for i in range(6):
            w,b,k,m,s,o = [tensor(pack[f"l{i}_{a}"]) for a in range(6)]
            k = (k[:,lag.clamp_min(0)] * (lag>=0)).contiguous()
            self.layers.append((w,b,k,m,s,o))
        self.w, self.b, self.q = [tensor(pack[key]) for key in ("W","bias","q")]
        self.min_gap = self.lead = 1e6
        self.max_diff = 0.
        self.near = self.corrected = self.ops = 0
        self.unique, self.rev = np.unique(mm.reshape(-1,6144),axis=0,return_inverse=True)
        self.rev = self.rev.reshape(5,5,5)
        self.unique = self.unique.reshape(-1,6,1024)
        self.root = branch(self.unique,range(len(self.unique)))
        self.first = tensor(self.unique[:,0])

    def op(self, x, j):
        self.ops += x.shape[0]
        w,b,k,m,s,o = self.layers[j]
        drive = fn.linear(x,w,b)
        y = torch.bmm(k, drive.permute(2,1,0).contiguous())
        return y.permute(2,1,0).contiguous().sub_(m).mul_(s).add_(o).sigmoid_()

    def counts(self, p, u, terminal=False, metrics=False):
        sums = p.cumsum(1)
        v = sums + u[:,None,:] if metrics else sums.add_(u[:,None,:])
        gap = v.round().sub_(v).abs_()
        low = float(gap.amin())
        self.min_gap = min(self.min_gap,low)
        rem = v[:,-1].frac() if terminal else None
        z = v.floor_()
        if low < 1e-11:
            for a,t,h in (gap < 1e-11).nonzero().tolist():
                val = Fraction(float(u[a,h])) + sum(Fraction(float(vv)) for vv in p[a,:t+1,h])
                self.near += 1
                self.corrected += int(int(val)!=int(z[a,t,h]))
                z[a,t,h] = int(val)
                if t == 99 and terminal:
                    rem[a,h] = float(val-int(val))
        x = torch.empty_like(z)
        x[:,0] = z[:,0]
        torch.sub(z[:,1:], z[:,:-1], out=x[:,1:])
        lo, hi = torch.aminmax(x)
        assert float(lo) >= 0 and float(hi) <= 1
        if metrics:
            errors = z.sub_(sums).abs_()
            rem = torch.stack((errors.mean(1),errors[:,-1],(errors>.5).sum(1).double()*.01),dim=0)
        return x, rem

    def predecessor(self, x, state):
        out = []
        for j in range(6):
            x, rem = self.counts(self.op(x,j),state[:,j],terminal=True)
            out.append(rem)
        return torch.stack(out,1)

    def target(self, x, state, frozen):
        p0 = self.op(x,0)
        self.state = state
        self.pred = np.empty((len(self.unique),len(x)),dtype=np.int8)
        self.base = int(self.rev[0,4,0])
        self.frozen = frozen
        x0,e0 = self.counts(p0,state[:,0],metrics=True)
        x1,e1 = self.counts(p0,torch.full_like(state[:,0],.5),metrics=True)
        assert float(e1[2].amax()) == 0.
        errors = ((e1-e0) @ self.first.T + e0.sum(2,keepdim=True)) / 1024.
        for cols, children in self.root:
            self.step(torch.where(cols,x1,x0),1,children)
        return self.pred, errors.permute(2,1,0).numpy()

    def step(self,x,j,children):
        p = self.op(x,j)
        for cols, nxt in children:
            y,_ = self.counts(p, torch.where(cols,.5,self.state[:,j]))
            if j < 5:
                self.step(y,j+1,nxt)
            else:
                assert len(nxt) == 1
                i = nxt[0]
                score = (fn.linear(y,self.w,self.b)*self.q).sum(1)
                best = score.topk(2,dim=1).values
                self.lead = min(self.lead,float((best[:,0]-best[:,1]).amin()))
                assert self.lead > 0 and torch.isfinite(score).all()
                self.pred[i] = score.argmax(1).numpy()
                if i == self.base:
                    self.max_diff = max(self.max_diff,float(abs(score.numpy()-self.frozen).max()))
                    assert self.max_diff < 1e-9
                    assert np.array_equal(self.pred[i],self.frozen.argmax(1))

def replay(base, validfile, out):
    if not __debug__:
        raise RuntimeError("Enable assertions")
    out.mkdir(parents=True, exist_ok=False)
    t0 = time.perf_counter()
    packs,target,valid,rows,oldpanel,audit = design(base,validfile,out)
    audit["runs"] = []
    for i, (pack,mm) in enumerate(packs):
        seed = MODELS[i]
        tic = time.perf_counter()
        model = Model(pack,mm)
        pred = np.empty((57,N),np.int8)
        err = np.empty((57,N,3))
        for a in range(0,N,BATCH):
            s = slice(a,min(a+BATCH,N))
            state = torch.full((s.stop-a,6,1024),.5,dtype=torch.float64)
            for j in range(3):
                state = model.predecessor(tensor(valid[rows[s,j]]),state)
                assert ((state>=0)&(state<1)).all()
            pred[:,s],err[:,s] = model.target(tensor(target[s]),state,pack["rounded"][s])
            rep = anchors(pred[:,s][model.rev] != pack["rounded"][s].argmax(1))
            assert np.array_equal(rep, oldpanel[:,i,s])
            print("BATCH",seed,s.stop,"network",round(time.perf_counter()-tic,2),
                  "total",round(time.perf_counter()-t0,2),"utc",now(),flush=True)
        np.savez_compressed(out/f"raw_{seed}.npz", pred=pred, err=err, rev=model.rev)
        rec = dict(model=seed, seconds=time.perf_counter()-tic,
                   layer_calls_in_record_units=model.ops, min_gap=model.min_gap,
                   near=model.near, corrected=model.corrected, min_lead=model.lead,
                   reset_diff=model.max_diff, d48b_matches=N*4)
        audit["runs"].append(rec)
        dump(out/f"audit_{seed}.json",rec)
        print("MODEL",rec,flush=True)
        del model
    audit.update(elapsed=time.perf_counter()-t0,finish_utc=now())
    dump(out/"audit.json",audit)
    print("DONE",audit["elapsed"],flush=True)

if __name__ == "__main__":
    replay(*(Path(arg).resolve() for arg in sys.argv[1:]))
