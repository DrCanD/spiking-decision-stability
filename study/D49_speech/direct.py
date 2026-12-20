"""Uncached network check on the final two fixed panel rows under every mask."""
import replay
import sys
import json
import time
from pathlib import Path
from fractions import Fraction
import torch
import torch.nn.functional as fn
import numpy as np
from design import N, MODELS, HERE, sha

class Plain:
    def __init__(self,pack):
        self.net = []
        self.gap = self.lead = 1e9
        self.near = 0
        index = torch.arange(100)
        delta = index[:, None] - index
        for j in range(6):
            w,b,k,m,s,o = (torch.from_numpy(pack[f"l{j}_{i}"]) for i in range(6))
            kernel = k[:,delta.clamp_min(0)] * (delta >= 0)
            self.net.append((w,b,kernel,m,s,o))
        self.w,self.b,self.q = [torch.from_numpy(pack[k]) for k in ("W","bias","q")]

    def evaluate(self, x, state):
        x = torch.as_tensor(x,dtype=torch.float64)
        carry = []
        for j,(w,b,k,m,s,o) in enumerate(self.net):
            y = fn.linear(x,w,b)
            filtered = torch.bmm(k,y.permute(2,1,0).contiguous())
            p = ((filtered.permute(2,1,0).contiguous()-m)*s+o).sigmoid()
            prefix = p.cumsum(1)
            v = prefix + state[:,j:j+1]
            c = v.floor()
            rem = v[:,-1].frac()
            gap = abs(v-v.round())
            self.gap = min(self.gap,float(gap.amin()))
            if self.gap < 1e-11:
                for a,t,h in (gap < 1e-11).nonzero().tolist():
                    val = Fraction(float(state[a,j,h])) + sum(Fraction(float(vv)) for vv in p[a,:t+1,h])
                    c[a,t,h] = int(val)
                    if t == 99:
                        rem[a,h] = float(val-int(val))
                    self.near += 1
            x = torch.diff(c,dim=1,prepend=torch.zeros_like(c[:,:1]))
            assert ((x==0)|(x==1)).all()
            if j == 0:
                e = (c-prefix).abs().numpy()
                stats = np.stack((e.mean((1,2)),e[:,-1].mean(1),(e>.5).mean((1,2))),axis=-1)
            carry.append(rem)
        scores = (fn.linear(x,self.w,self.b)*self.q).sum(1)
        best = scores.topk(2,dim=1).values
        self.lead = min(self.lead,float((best[:,0]-best[:,1]).amin()))
        assert self.lead > 0
        return scores.argmax(1).numpy(),torch.stack(carry,1),stats

def run(base, validfile, out):
    if not __debug__:
        raise RuntimeError("Enable assertions")
    start = time.perf_counter()
    folder = out/"direct"
    folder.mkdir(exist_ok=False)
    packs,target,valid,rows,_,audit = replay.design(base,validfile,folder)
    main = json.loads((out/"audit.json").read_bytes())
    assert main["models"] == audit["models"]
    assert N % replay.BATCH == 2
    s = slice(N-2,N)
    checks = dict(source=sha(HERE/"direct.py"), started=replay.now(), networks=[])
    for i,(pack,mm) in enumerate(packs):
        seed = MODELS[i]
        plain = Plain(pack)
        raw = np.load(out/f"raw_{seed}.npz")
        state = torch.full((2,6,1024),.5,dtype=torch.float64)
        for j in range(3):
            _,state,_ = plain.evaluate(valid[rows[s,j]],state)
        masklist = np.unique(mm.reshape(-1,6144),axis=0).reshape(-1,6,1024)
        pred,errs = raw["pred"][:,s],raw["err"][:,s]
        maximum = 0.
        for k,mask in enumerate(masklist):
            init = state.clone()
            init[:,torch.from_numpy(mask)] = .5
            guess,_,err = plain.evaluate(target[s],init)
            assert np.array_equal(guess,pred[k])
            maximum = max(maximum,float(np.max(abs(err-errs[k]))))
        assert maximum < 1e-11 and len(masklist) == 57
        rec = dict(seed=seed,matched=pred.size,error_diff=maximum,near=plain.near,
                   min_gap=plain.gap,min_lead=plain.lead)
        checks["networks"].append(rec)
        print("DIRECT",rec,flush=True)
        del plain
    checks.update(seconds=time.perf_counter()-start,finished=replay.now())
    replay.dump(folder/"audit_direct.json",checks)

if __name__ == "__main__":
    run(*(Path(arg).resolve() for arg in sys.argv[1:]))
