"""Reproduce D48 and D48b tables from the anonymous binary panels."""
import os
for v in ("OPENBLAS_NUM_THREADS","MKL_NUM_THREADS","OMP_NUM_THREADS"):
    os.environ[v]="1"
from pathlib import Path
import argparse
import hashlib
import csv
import io
import json
import numpy as np

HERE=Path(__file__).resolve().parent
N=498
M=3*N
SCHEDULE=("carry_all","reset_first_three","reset_last_three","reset_all")

def sha(name):
    return hashlib.sha256((HERE/name).read_bytes()).hexdigest()

def fixed_lists(data):
    family=data["family"]
    paired=data["observed"]
    assert family.shape==paired.shape==(M,)
    assert family.sum()==547 and paired.sum()==294 and not (paired & ~family).any()
    tests={"family":family}
    for rule in ("reset_gap","mf_gap"):
        scores=data[rule]
        assert len(scores)==M and np.isfinite(scores).all() and np.all(scores>=0)
        remaining=np.flatnonzero(~paired)
        order=remaining[np.argsort(scores[remaining],kind="stable")]
        selected=paired.copy()
        selected[order[:253]]=True
        assert selected.sum()==547 and scores[order[252]]<scores[order[253]]
        tests["matched+"+rule]=selected
    return tests

def pct(a,b):
    return 100*float(a)/float(b) if b else ""

def bootstrap(seed):
    return np.random.default_rng(seed).multinomial(N,np.full(N,1/N),size=20000).astype(float)

def sample(weights,values):
    return weights@np.asarray(values).reshape(-1,3,N).sum(1).T.astype(float)

def limits(nums,den):
    ok=den>0
    if not ok.any():
        return "",""
    return tuple(np.percentile(100*nums[ok]/den[ok],(2.5,97.5)))

def score(design,eligible,events,tests,w):
    assert eligible.shape==events.shape==(M,)
    assert (events<=eligible).all()
    total=eligible.sum()
    positives=events.sum()
    family=tests["family"]
    fhit=events*family
    n,e=sample(w,[eligible,events]).T
    rows=[]
    for rule,flag in tests.items():
        hit=events*flag
        remaining=eligible*(~flag)
        miss=events-hit
        h,diff,remain,missed=sample(w,[hit,fhit-hit,remaining,miss]).T
        record=dict(**design,rule=rule,n=int(total),changed=int(positives),changed_pct=pct(positives,total),
                    flagged=int(total-remaining.sum()),unflagged=int(remaining.sum()),caught=int(hit.sum()),
                    missed=int(miss.sum()),recall_pct=pct(hit.sum(),positives),miss_unflagged_pct=pct(miss.sum(),remaining.sum()),
                    family_only_catches=int((fhit*(~flag)).sum()),comparator_only_catches=int((hit*(~family)).sum()),
                    family_recall_advantage_pp=pct(fhit.sum()-hit.sum(),positives))
        for name,num,den in [("changed",e,n),("recall",h,e),("miss_unflagged",missed,remain),
                             ("family_recall_advantage",diff,e)]:
            record[name+"_lo"],record[name+"_hi"]=limits(num,den)
        rows.append(record)
    return rows

def archive(data,tests):
    audit=json.loads((HERE/"alignment.json").read_bytes())
    assert [m["seed"] for m in audit["networks"]]==[42,123,999]
    assert all(m[k+"_max_absolute_difference"]==0 for m in audit["networks"] for k in ("rounded","mf"))
    assert audit["aggregate_counts"]["mixed"]["changed"]==10765
    assert audit["aggregate_counts"]["speaker"]["changed"]==10491
    w=bootstrap(480032)
    d=data["depth"]
    x=data["changed"]
    assert x.dtype==bool and x.shape==(2,3,3,N) and d.shape==(2,3,N)
    assert np.min(d)>=0 and np.max(d)<20382
    assert not (x&(d[:,:,None,:]==0)).any()
    case=json.loads((HERE/"miss_audit.json").read_bytes())
    missed=np.argwhere(x & ~tests["family"].reshape(1,1,3,N))
    assert missed.shape==(1,4)
    k,j,i,t=missed[0]
    assert k==1 and d[k,j,t]==case["prior_commands"]==6
    assert (93532,93533,93534)[j]==case["order_seed"]
    assert (42,123,999)[i]==case["model_seed"]
    assert case["decision_changed"] and case["reset_prefix_and_recorded_prefixes_passed"]==65
    assert max(case["reset_score_error"],case["max_stream_score_error"])<1e-9
    summary=[]
    depths=[]
    for k,name in enumerate(("mixed","speaker")):
        lifetime=np.broadcast_to(d[k,:,None,:],(3,3,N)).reshape(3,M)
        present=x[k].reshape(3,M)
        for subset,include in [("all",lifetime>=0),("later",lifetime>0),("start",lifetime==0)]:
            successes=present & include
            ns=include.sum(0)
            affected=successes.sum(0)
            for unit,den,num in [("presentations",ns,affected),("targets",(ns>0).astype(int),(affected>0).astype(int))]:
                summary.extend(score(dict(condition=name,scope=subset,unit=unit),den,num,tests,w))
        for j,sid in enumerate((93532,93533,93534)):
            dep=d[k,j]
            depths.append(dict(condition=name,order=sid,targets=N*3,starts=int((dep==0).sum()*3),
                               min_depth=int(dep.min()),median_depth=float(np.median(dep)),max_depth=int(dep.max()),
                               changed=int(present[j].sum()),missed_family=int(present[j,~tests["family"]].sum()),
                               missed_combined_reset=int(present[j,~tests["matched+reset_gap"]].sum()),
                               missed_combined_mf=int(present[j,~tests["matched+mf_gap"]].sum())))
    return {"archive.csv":summary,"depths.csv":depths}

def new_triples(tests):
    audit=json.loads((HERE/"audit_b.json").read_bytes())
    assert audit["seed"]==480033 and audit["unique_triples"]==N and audit["policies"]==list(SCHEDULE)
    assert audit["eligible"]==192 and audit["excluded"]==64
    assert audit["source_hash"]==sha("run_three.py") and audit["protocol_hash"]==sha("protocol_b.md")
    assert audit["masks_hash"]==sha("panel.npz")
    assert audit["targets"]==N and audit["unique_speakers"]==192
    assert audit["unique_recordings"]==1236 and audit["threads"]==4 and audit["batch"]==16
    assert sum(a["calls_in_record_units"] for a in audit["records"])==10458
    assert all(a["near_thresholds"]==0 and a["min_threshold_gap"]>1e-11 for a in audit["records"])
    assert [a["model"] for a in audit["records"]]==[42,123,999]
    assert all(a["max_reset_score_difference"]<1e-9 and a["min_score_lead"]>0 for a in audit["records"])
    w=bootstrap(4800331)
    x=np.load(HERE/"triples.npz",allow_pickle=False)["changed"]
    assert x.dtype==bool and x.shape==(4,3,N) and not x[-1].any()
    assert audit["changed_counts"]==x.sum((1,2)).tolist()
    y=x.reshape(4,M).astype(int)
    rows=[]
    for j,name in enumerate(SCHEDULE):
        rows.extend(score(dict(policy=name),np.ones(M,dtype=int),y[j],tests,w))
    changes=[]
    for a,b in ((1,2),(1,0),(2,0)):
        delta=y[a]-y[b]
        samples=sample(w,[delta])[:,0]*100/M
        lo,hi=np.percentile(samples,(2.5,97.5))
        changes.append(dict(policy=SCHEDULE[a],reference=SCHEDULE[b],n=M,
          policy_changed=int(y[a].sum()),reference_changed=int(y[b].sum()),
          both=int((y[a]*y[b]).sum()),policy_only=int((delta>0).sum()),reference_only=int((delta<0).sum()),
          change_rate_difference_pp=pct(delta.sum(),M),difference_lo=lo,difference_hi=hi))
    by_model=[dict(seed=s,targets=N,**{name:int(x[j,i].sum()) for j,name in enumerate(SCHEDULE)})
              for i,s in enumerate((42,123,999))]
    return {"triples.csv":rows,"contrasts.csv":changes,"by_model.csv":by_model}

def save(name,rows,write):
    stream=io.StringIO()
    writer=csv.DictWriter(stream,fieldnames=list(rows[0]),lineterminator="\n")
    writer.writeheader()
    for row in rows:
        writer.writerow({k:format(v,".8f") if isinstance(v,(float,np.floating)) else v for k,v in row.items()})
    output=stream.getvalue().encode()
    if write:
        (HERE/name).write_bytes(output)
    else:
        assert (HERE/name).read_bytes()==output,name

if __name__=="__main__":
    if not __debug__:
        raise RuntimeError("Run without optimization.")
    ap=argparse.ArgumentParser()
    ap.add_argument("--write",action="store_true")
    ap.add_argument("--archive-only",action="store_true")
    opts=ap.parse_args()
    inputs=np.load(HERE/"panel.npz",allow_pickle=False)
    tests=fixed_lists(inputs)
    results=archive(inputs,tests)
    if not opts.archive_only:
        results.update(new_triples(tests))
    for name,rows in results.items():
        save(name,rows,opts.write)
    print("Wrote" if opts.write else "Verified",len(results),"tables, with 20,000 paired bootstrap draws per analysis.")
    print("PASS")
