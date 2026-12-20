"""Construct the anonymous D48 panel from D32, D42 and earlier archived predictions."""
import os
for var in ("OPENBLAS_NUM_THREADS","OMP_NUM_THREADS","MKL_NUM_THREADS"):
    os.environ[var]="1"
from pathlib import Path
import hashlib
import json
import numpy as np

HERE=Path(__file__).resolve().parent
SEEDS=(42,123,999)
ORDERS=(93532,93533,93534)
CONDITIONS=("mixed","speaker")
N=498
R=20382

def sha(file):
    with file.open("rb") as f:
        return hashlib.file_digest(f,"sha256").hexdigest()

def gap(x):
    ordered=np.sort(x,axis=1)
    return ordered[:,-1]-ordered[:,-2]

def prepare(base):
    s=base/"stream_calibration"
    d=base/"D32"/"ssc"
    p=base/"D42_holdout"/"release"
    experiments=base.parent/"03_Deneyler"
    c=experiments/"D11B_Yuksek_Dogruluk"
    digest={name:value for value,name in (line.split("  ",1) for line in (s/"checksums.sha256").read_text().splitlines())}
    fz=json.loads((d/"frozen.json").read_bytes())
    assert sha(d/"panel.npz")==fz["panel.npz"]
    assert sha(c/"ssc100_test.npy")==fz["ssc100_test.npy"]
    assert sha(c/"ssc_kisi_kayitlari.npz")==fz["ssc_kisi_kayitlari.npz"]
    test_sp=np.load(c/"ssc_kisi_kayitlari.npz")["test_speaker"]
    old={key:val for val,key in (line.split("  ",1) for line in (p/"SHA256SUMS").read_text().splitlines())}
    assert old["panel.npz"]==sha(p/"panel.npz")
    t0=np.load(d/"panel.npz")
    target=t0["test_id"]
    assert len(target)==N and len(np.unique(test_sp[target]))==N
    t=np.load(p/"panel.npz")
    family=t["family"][:33].any(0)
    observed=t["matched"][:32].any(0)
    assert family.sum()==547 and observed.sum()==294 and not (observed&~family).any()
    data={"family":family,"observed":observed,"reset_gap":t["reset_gap"],"mf_gap":t["mf_gap"]}
    audit={"target_count":N,"sample_seeds":list(SEEDS),"order_seeds":list(ORDERS),
           "test_sha256":fz["ssc100_test.npy"],"D32_index_map_sha256":fz["panel.npz"],
           "D42_panel_sha256":old["panel.npz"],"networks":[]}
    # Check identities before extracting any changed outcomes.
    for i,seed in enumerate(SEEDS):
        name=f"SSC_{seed}"
        archive=s/("allcarry_"+name+"_full")
        path=archive/"source.npz"
        assert sha(path)==digest[path.relative_to(s).as_posix()]
        assert sha(d/(name+".npz"))==fz[name+".npz"]
        cfg=json.loads((archive/"stream.json").read_bytes())
        meta=[]
        for suffix in ("","_full"):
            path25=experiments/"D25"/(name+suffix)
            info=json.loads((path25/"forward.json").read_bytes())
            assert (info["L"], info["hidden"], info["beta"], info["zb"])==(6,1024,12.,True)
            assert info["ck_sha"]==cfg["sha"] and info["x_sha"]==cfg["x_sha"]==fz["ssc100_test.npy"]
            assert fz[info["checkpoint"]]==info["ck_sha"]
            assert sha(c/"agirliklar"/info["checkpoint"])==cfg["sha"]
            assert sha(path25/"readout.npz")==info["readout_sha"]
            meta.append(info)
        assert cfg["bad"]==0 and cfg["test_n"]==R
        ref=np.load(d/(name+".npz"))
        src=np.load(path)
        assert np.array_equal(src["ids"],np.arange(R)) and np.array_equal(src["speaker"],test_sp)
        assert np.array_equal(target,ref["id"])
        # IDs are in original test order for a full archive. Keep the join explicit.
        pos=np.searchsorted(src["ids"],target)
        assert np.array_equal(src["ids"][pos],target)
        assert np.array_equal(src["labels"][pos],ref["labels"])
        stats={"seed":seed,"source_sha256":sha(path),"model_sha256":cfg["sha"],"source_precision":str(src["rounded"].dtype)}
        assert stats["source_precision"]=="float64"
        for key in ("rounded","mf"):
            a,b=ref[key],src[key][pos]
            assert a.dtype==b.dtype==np.float64
            stats[key+"_max_absolute_difference"]=float(np.max(np.abs(a-b)))
            stats[key+"_class_mismatches"]=int(np.sum(a.argmax(1)!=b.argmax(1)))
            assert stats[key+"_class_mismatches"]==0
            assert stats[key+"_max_absolute_difference"]<1.e-9
            gap_key="reset_gap" if key=="rounded" else "mf_gap"
            assert np.array_equal(gap(a),data[gap_key][i*N:(i+1)*N])
        print("Reference audit",stats,flush=True)
        audit["networks"].append(stats)
    (HERE/"alignment.json").write_text(json.dumps(audit,indent=2)+"\n",encoding="utf-8")
    return s,digest,data,audit,target

def build(base):
    s,digest,data,audit,target=prepare(base)
    # Histories are shared by all three networks. Keep lengths, never speaker IDs.
    starts=np.zeros((2,3,N),dtype=np.int32)
    changes=np.zeros((2,3,3,N),dtype=bool)
    total=np.zeros((2,4),dtype=int)
    for i,seed in enumerate(SEEDS):
        folder=s/f"allcarry_SSC_{seed}_full"
        src=np.load(folder/"source.npz")
        centers=src["rounded"].argmax(1)
        ids=np.searchsorted(src["ids"],target)
        speakers=src["speaker"]
        stream=json.loads((folder/"stream.json").read_bytes())
        hashes={}
        for k,cond in enumerate(CONDITIONS):
            for j,sid in enumerate(ORDERS):
                name=f"all_{cond}_{sid}"
                path=folder/(name+".npz")
                report=json.loads((folder/(name+".json")).read_bytes())
                assert sha(path)==digest[path.relative_to(s).as_posix()]==report["data"]
                hashes[name]=report["data"]
                assert report["metric"] in stream["results"]
                z=np.load(path)
                order=np.random.default_rng(sid).permutation(R)
                if k==1:
                    order=order[speakers[order].argsort(kind="stable")]
                assert np.array_equal(order,z["order"])
                restart=np.zeros(R,dtype=bool)
                restart[0]=True
                if k==1:
                    restart[1:]=speakers[order[1:]]!=speakers[order[:-1]]
                assert np.array_equal(restart,z["restart"])
                # Predictions are already in test-record order. Restart flags are sequential.
                inverse=np.argsort(order)
                r=restart[inverse]
                delay=np.arange(R)-np.maximum.accumulate(np.where(restart,np.arange(R),0))
                depth=delay[inverse][ids].astype(np.int32)
                if i==0:
                    starts[k,j]=depth
                assert np.array_equal(starts[k,j],depth)
                pred=z["pred"]
                assert np.array_equal(z["scores"].argmax(1),pred)
                assert not (pred[r]!=centers[r]).any()
                diff=pred!=centers
                assert int(diff.sum())==report["metric"]["flips"]
                assert restart.sum()==report["metric"]["starts"]
                changes[k,j,i]=diff[ids]
                total[k]+=[len(diff),int(diff.sum()),int(r.sum()),int((pred==src["labels"]).sum())]
        audit["networks"][i]["stream_sha256"]=hashes
    assert total.tolist()==[[183438,10765,9,151706],[183438,10491,4482,151707]]
    audit["aggregate_counts"]={c:dict(zip(("presentations","changed","starts","correct"),vals)) for c,vals in zip(CONDITIONS,total.tolist())}
    (HERE/"alignment.json").write_text(json.dumps(audit,indent=2)+"\n",encoding="utf-8")
    np.savez_compressed(HERE/"panel.npz",depth=starts,changed=changes,**data)
    print("Both full cohorts and all 18 order vectors agree.")
if __name__=="__main__":
    import sys
    if not __debug__:
        raise RuntimeError("Run with assertions enabled.")
    build(Path(sys.argv[1]).resolve())
