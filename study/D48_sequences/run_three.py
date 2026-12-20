"""CPU-only replay of fresh ordered triples, from privately held project inputs."""
import os
for var in ("OPENBLAS_NUM_THREADS","OMP_NUM_THREADS","MKL_NUM_THREADS"):
    os.environ[var]="4"
import time
from pathlib import Path
import json
import hashlib
from fractions import Fraction
import numpy as np
import torch
import torch.nn.functional as fn
from extract import HERE,sha,SEEDS,N

torch.set_num_threads(4)
torch.set_grad_enabled(False)
BATCH=16
POLICIES=["carry_all","reset_first_three","reset_last_three","reset_all"]

def dump(path,record):
    path.write_text(json.dumps(record,indent=2)+"\n",encoding="utf8")

def design(root,validfile,out):
    d=root/"D32"/"ssc"
    ref=json.loads((d/"frozen.json").read_bytes())
    meta=root.parent/"03_Deneyler"/"D11B_Yuksek_Dogruluk"/"ssc_kisi_kayitlari.npz"
    for f in (validfile,meta,d/"panel.npz"):
        assert sha(f)==ref[f.name]
    panel=np.load(d/"panel.npz")
    speakers=np.load(meta)
    source=speakers["cal_speaker"]
    test=speakers["test_speaker"]
    excluded=np.unique(source[panel["val_id"]])
    eligible=np.setdiff1d(np.unique(source),np.union1d(excluded,np.unique(test)))
    assert len(eligible)==192 and len(excluded)==64
    assert len(np.unique(test[panel["test_id"]]))==N
    rng=np.random.default_rng(480033)
    rows=[]
    for _ in range(N):
        draw=rng.choice(eligible,size=3,replace=False)
        rows.append([rng.choice(np.flatnonzero(source==sp)) for sp in draw])
    rows=np.asarray(rows,dtype="<i8")
    assert len(np.unique(rows,axis=0))==N
    assert not np.intersect1d(source[rows],np.union1d(excluded,np.unique(test))).size
    assert all(len(np.unique(sp))==3 for sp in source[rows])
    valid=np.load(validfile,mmap_mode="r")
    assert np.array_equal(valid[panel["val_id"]],panel["val"])
    audit=dict(seed=480033,eligible=192,excluded=64,targets=N,
               unique_triples=len(np.unique(rows,axis=0)),unique_recordings=int(np.unique(rows).size),
               unique_speakers=int(np.unique(source[rows]).size),
               triple_digest=hashlib.sha256(rows.tobytes()).hexdigest(),
               source_hash=sha(HERE/"run_three.py"),protocol_hash=sha(HERE/"protocol_b.md"),
               validation_hash=ref[validfile.name],target_panel_hash=ref["panel.npz"],
               masks_hash=sha(HERE/"panel.npz"),policies=POLICIES,threads=torch.get_num_threads(),
               batch=BATCH,torch=str(torch.__version__),numpy=np.__version__)
    dump(out/"design.json",audit)
    print("DESIGN",audit,flush=True)
    return d,ref,panel["test"],valid,rows,audit

def tensor(a):
    return torch.as_tensor(a,device="cpu",dtype=torch.float64)

class Replay:
    def __init__(self,pack):
        self.layers=[]
        t=torch.arange(100)
        lag=t[:,None]-t
        for j in range(6):
            layer=[tensor(pack[f"l{j}_{k}"]) for k in range(6)]
            layer[2]=(layer[2][:,lag.clamp_min(0)]*(lag>=0)).contiguous()
            self.layers.append(layer)
        self.w=tensor(pack["W"])
        self.bias=tensor(pack["bias"])
        self.q=tensor(pack["q"])
        self.mingap=1.
        self.near=0
        self.corrections=0

    def call(self,x,start):
        phases=[]
        for i,(w,b,k,mu,scale,offset) in enumerate(self.layers):
            drive=fn.linear(x,w,b)
            y=torch.bmm(k,drive.permute(2,1,0).contiguous())
            p=((y.permute(2,1,0).contiguous()-mu)*scale+offset).sigmoid()
            u=start[:,i:i+1]
            prefix=p.cumsum(1)+u
            rem=prefix[:,-1].frac()
            z=prefix.floor()
            gap=(prefix-prefix.round()).abs()
            low=float(gap.amin())
            self.mingap=min(low,self.mingap)
            if low<1.e-11:
                for row,t,j in (gap<1.e-11).nonzero().tolist():
                    val=Fraction(float(u[row,0,j]))+sum(Fraction(float(v)) for v in p[row,:t+1,j])
                    self.near+=1
                    self.corrections+=int(int(val)!=int(z[row,t,j]))
                    z[row,t,j]=int(val)
                    if t==99:
                        rem[row,j]=float(val-int(val))
            x=torch.diff(z,dim=1,prepend=torch.zeros_like(z[:,:1]))
            assert ((x==0)|(x==1)).all()
            phases.append(rem)
        return (fn.linear(x,self.w,self.bias)*self.q).sum(1),torch.stack(phases,dim=1)

def run(root,validfile,out):
    if not __debug__:
        raise RuntimeError("Run with assertions enabled.")
    out.mkdir(exist_ok=True,parents=True)
    begin=time.perf_counter()
    d,ref,target,valid,rows,audit=design(root,validfile,out)
    decisions=np.empty((4,3,N),np.int8)
    expected=np.empty((3,N),np.int8)
    records=[]
    for i,seed in enumerate(SEEDS):
        tic=time.perf_counter()
        file=d/f"SSC_{seed}.npz"
        assert sha(file)==ref[file.name]
        pack=np.load(file)
        assert np.array_equal(pack["id"],np.load(d/"panel.npz")["test_id"])
        model=Replay(pack)
        expected[i]=pack["rounded"].argmax(1)
        err=0.
        min_lead=float("inf")
        for off in range(0,N,BATCH):
            sl=slice(off,min(N,off+BATCH))
            n=len(target[sl])
            state=torch.full((n,6,1024),.5,dtype=torch.float64)
            for j in range(3):
                _,state=model.call(tensor(valid[rows[sl,j]]),state)
            assert ((state>=0)&(state<1)).all()
            keep=state.clone()
            x=tensor(target[sl])
            for j,policy in enumerate(POLICIES):
                init=state.clone()
                if policy=="reset_first_three":
                    init[:,:3]=.5
                elif policy=="reset_last_three":
                    init[:,3:]=.5
                elif policy=="reset_all":
                    init.fill_(.5)
                score,_=model.call(x,init)
                assert torch.isfinite(score).all()
                best=score.topk(2,dim=1).values
                min_lead=min(min_lead,float((best[:,0]-best[:,1]).amin()))
                decisions[j,i,sl]=score.argmax(1).numpy()
                if policy=="reset_all":
                    err=max(err,float(np.max(np.abs(score.numpy()-pack["rounded"][sl]))))
                    assert err<1e-9 and np.array_equal(decisions[j,i,sl],expected[i,sl])
            assert torch.equal(keep,state)
            if off==0 or (off+BATCH)%128==0 or off+BATCH>=N:
                print("PROGRESS",seed,off+n,"elapsed",round(time.perf_counter()-tic,3),
                      "total",round(time.perf_counter()-begin,3),"max_reset_diff",err,flush=True)
        assert min_lead>0
        records.append(dict(model=seed,pack_hash=ref[file.name],calls_in_record_units=N*7,
                       min_threshold_gap=model.mingap,near_thresholds=model.near,corrected_floors=model.corrections,
                       min_score_lead=min_lead,max_reset_score_difference=err,seconds=time.perf_counter()-tic))
        np.savez_compressed(out/f"pred_{seed}.npz",scores_argmax=decisions[:,i],reset=expected[i])
        print("DONE",records[-1],flush=True)
        del model
    changes=decisions!=expected[None,...]
    assert not changes[-1].any()
    audit["records"]=records
    audit["elapsed_seconds"]=time.perf_counter()-begin
    audit["changed_counts"]=changes.sum((1,2)).tolist()
    np.savez_compressed(out/"triples.npz",changed=changes)
    dump(out/"audit_b.json",audit)
    print("COMPLETE",audit["elapsed_seconds"],audit["changed_counts"],flush=True)

if __name__=="__main__":
    import sys
    run(*(Path(p).resolve() for p in sys.argv[1:]))
