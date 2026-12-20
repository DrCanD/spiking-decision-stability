"""Reproduce the D49 tables from anonymous outcomes. Requires only NumPy."""
import os
for k in ("MKL_NUM_THREADS","OPENBLAS_NUM_THREADS","OMP_NUM_THREADS"):
    os.environ[k] = "1"
import argparse
import csv
import io
import json
import numpy as np
from design import (HERE, N, MODELS, SEEDS, D48, POLICIES, BUDGET, START_HASHES,
                    digest, sha, masks, anchors)

FIELDS = ("disagreement_pct","accuracy_pct","mean_abs_events","above_half_pct",
          "target_prefix_mae","target_terminal_mae","target_prefix_above_half_pct")
SCALE = np.array([100,100,1,100,1,1,100])
PAIRS = ((0,3),(0,1),(0,2),(0,4),(4,3),(4,0),(2,3))

def load():
    audit = json.loads((HERE/"audit.json").read_bytes())
    assert audit["triple_digest"] == D48
    assert audit["threads"] == 4 and audit["batch"] == 16
    assert audit["mask_seeds"] == list(SEEDS)
    assert all(sha(HERE/f)==h for f,h in audit["hashes"].items())
    direct = audit["direct"]
    assert direct["source"] == sha(HERE/"direct.py")
    assert [r["seed"] for r in direct["networks"]] == list(MODELS)
    assert all(r["matched"]==114 and r["error_diff"]<1e-11 and r["min_lead"]>0
               for r in direct["networks"])
    four = audit["four"]
    assert four["plan_hash"] == sha(HERE/"supplement.md")
    assert four["source_hash"] == sha(HERE/"four.py")
    assert four["scale"] == 2**48
    panel = dict(np.load(HERE/"panel.npz",allow_pickle=False))
    assert set(panel) == {"changed","correct","errors","order"}
    assert all(digest(v)==audit["panel_digest"][k] for k,v in panel.items())
    assert panel["changed"].shape == panel["correct"].shape == (3,57,N)
    assert panel["changed"].dtype == panel["correct"].dtype == bool
    assert panel["order"].shape == (3,6144)
    assert panel["errors"].shape == (3,34,N,5)
    assert np.isfinite(panel["errors"]).all()
    assert panel["errors"].min() >= -1e-12 and panel["errors"].max() <= 1
    changes, hits, errors, layer_counts = [], [], [], []
    for i,seed in enumerate(MODELS):
        rec = audit["models"][i]
        run = audit["runs"][i]
        counts = four["networks"][i]
        assert rec["seed"] == run["model"] == counts["seed"] == seed
        assert run["d48b_matches"] == N*4 and run["min_lead"] > 0
        assert run["reset_diff"] < 1e-9 and run["near"] >= run["corrected"] >= 0
        assert counts["integer_checks"] == N*1024*5
        assert counts["max_terminal_diff"] < 1e-11
        assert counts["max_carry_error"] <= .5 and counts["max_reset_error"] <= 1
        assert counts["min_clearance_units"] > 0 or counts["exact_fallbacks"] > 0
        assert rec["starts_hash"] == START_HASHES[i]
        order = panel["order"][i]
        assert digest(order.astype("<i8")) == rec["order_hash"]
        mm = masks(order)
        assert digest(mm) == rec["masks_hash"]
        layer_counts.append(mm.sum(-1))
        uu, rev = np.unique(mm.reshape(-1,6144),axis=0,return_inverse=True)
        rev = rev.reshape(5,5,5)
        _, first = np.unique(uu[:,:1024],axis=0,return_inverse=True)
        changes.append(panel["changed"][i,rev])
        hits.append(panel["correct"][i,rev])
        errors.append(panel["errors"][i,first[rev]])
    ch, ok, ee, layers = [np.stack(arr,axis=3) for arr in (changes,hits,errors,layer_counts)]
    old = anchors(ch)
    assert digest(old) == audit["d48b_digest"] == "f24c444d7d20475e17c8ed1241cd3a8bc46793c0a124eeb8c00e0a8597aba6da"
    assert old.sum((1,2)).tolist() == [85,40,89,0]
    assert not ch[:,4].any()
    assert not ((ok != ok[0,4,0]) & ~ch).any()
    assert np.allclose(ee[0,0,:,:, :,1],0,rtol=0,atol=1e-12)
    assert np.allclose(ee[0,4,:,:, :,4],0,rtol=0,atol=1e-12)
    assert np.array_equal(ee[0,1:4], np.broadcast_to(ee[0,4],ee[0,1:4].shape))
    assert np.array_equal(ee[1,1:4], np.broadcast_to(ee[1,0],ee[1,1:4].shape))
    values = np.concatenate((ch[...,None],ok[...,None],ee),axis=-1)
    return values,layers

def summarize(x,layers):
    base = x[0,4,0,...,1].astype(bool)
    tables = {"summary.csv":[], "by_model.csv":[], "by_mask.csv":[], "by_model_mask.csv":[]}
    for b,budget in enumerate(BUDGET):
        for p in ([0] if b in (0,4) else range(5)):
            name = "shared" if b in (0,4) else POLICIES[p]
            fixed = name in ("shared","validation") or (b==2 and p in (0,1))
            reps = [None] if fixed else range(5)
            def stats(m,r):
                ir = slice(None) if r is None else slice(r,r+1)
                im = slice(None) if m is None else slice(m,m+1)
                a = x[p,b,ir,im]
                n = a.shape[1]*N
                ok = a[...,1].astype(bool)
                ref = base[im]
                row = dict(reset_pct=b*25, policy=name, counters=budget)
                if m is not None:
                    row["model"] = MODELS[m]
                layer = layers[p,b,ir,im]
                row.update(pairs=n,masks=1 if fixed else len(a),
                           first_reset=layer[...,0].mean(),
                           changes=a[...,0].sum()/len(a),correct=ok.sum()/len(a),
                           gains=(ok & ~ref).sum()/len(a),losses=(~ok & ref).sum()/len(a),
                           tuples=n*1024)
                row.update(zip(FIELDS,a.mean((0,1,2))*SCALE))
                assert abs(row["gains"]-row["losses"]+ref.sum()-row["correct"])<1e-9
                return row
            tables["summary.csv"].append(stats(None,None))
            for m in range(3):
                tables["by_model.csv"].append(stats(m,None))
            for r in reps:
                sid = "fixed" if r is None else SEEDS[r]
                tables["by_mask.csv"].append(dict(mask_seed=sid,**stats(None,r)))
                for m in range(3):
                    row = dict(mask_seed=sid,**stats(m,r))
                    share = layers[p,b,0 if r is None else r,m]
                    row.update({f"layer_{i+1}":int(k) for i,k in enumerate(share)})
                    tables["by_model_mask.csv"].append(row)
    return tables

def contrast(x):
    rng = np.random.default_rng(490049)
    w = rng.multinomial(N,np.full(N,1/N),size=20000).astype(float)
    # Same speaker, mask seed and model alignment for every column.
    records, diffs, discord = [], [], []
    for label,bs in (("mean_25_50_75",slice(1,4)),(25,slice(1,2)),(50,slice(2,3)),(75,slice(3,4))):
        for l,r in PAIRS:
            prefix = dict(reset_pct=label,left=POLICIES[l],right=POLICIES[r])
            a = x[l,bs]
            b = x[r,bs]
            d = (a-b).mean(axis=(0,1,2))*SCALE
            left = a[...,0].astype(bool)
            right = b[...,0].astype(bool)
            discord.append(dict(**prefix,both=(left & right).mean()*3*N,
                                 left_only=(left & ~right).mean()*3*N,
                                 right_only=(right & ~left).mean()*3*N,
                                 neither=(~left & ~right).mean()*3*N))
            for k,field in enumerate(FIELDS):
                records.append(dict(**prefix,metric=field.replace("_pct","_pp")))
                diffs.append(d[:,k])
    mat = np.stack(diffs,1)
    sims = w @ mat / N
    lo,hi = np.percentile(sims,[2.5,97.5],axis=0)
    for k,row in enumerate(records):
        v = mat[:,k]
        row.update(estimate=v.mean(),lower95=lo[k],upper95=hi[k],
                   negative=int((v < -1e-12).sum()),tied=int((abs(v) <= 1e-12).sum()),
                   positive=int((v > 1e-12).sum()))
    return {"contrasts.csv":records,"discordance.csv":discord}

def table(name,rows,write):
    stream = io.StringIO()
    writer = csv.DictWriter(stream,fieldnames=list(rows[0]),lineterminator="\n")
    writer.writeheader()
    for row in rows:
        writer.writerow({k:format(0 if abs(v)<5e-10 else v,".8f")
                         if isinstance(v,(float,np.floating)) else v for k,v in row.items()})
    content = stream.getvalue().encode()
    if write:
        (HERE/name).write_bytes(content)
    else:
        assert (HERE/name).read_bytes() == content,name

if __name__ == "__main__":
    if not __debug__:
        raise RuntimeError("Enable assertions")
    parser = argparse.ArgumentParser()
    parser.add_argument("--write",action="store_true")
    opts = parser.parse_args()
    data, count = load()
    tables = summarize(data,count)
    tables.update(contrast(data))
    for file,rows in tables.items():
        table(file,rows,opts.write)
    print("Wrote" if opts.write else "Verified",len(tables),
          "tables, 57 unique masks/model, 1,494 pairs and 20,000 paired speaker draws.")
    print("PASS")
