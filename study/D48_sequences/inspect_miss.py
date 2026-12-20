"""Exploratory CPU recheck of the unique grouped-stream miss outside the list."""
from pathlib import Path
import json
import sys
import numpy as np
import torch
from run_three import Replay, tensor
from extract import sha, HERE, SEEDS, ORDERS, N

def verify(base):
    f=np.load(HERE/"panel.npz")
    m=np.argwhere(f["changed"] & ~f["family"].reshape(1,1,3,N))
    assert m.shape==(1,4)
    k,j,i,h=m[0]
    assert k==1
    seed=SEEDS[i]
    sid=ORDERS[j]
    d=base/"D32"/"ssc"
    raw=np.load(d/f"main/SSC_{seed}/raw.npz")
    assert sha(d/f"main/SSC_{seed}/raw.npz")==json.loads((d/"checksums.json").read_bytes())[f"main/SSC_{seed}/raw.npz"]
    target=np.load(d/"panel.npz")["test_id"][h]
    assert raw["id"][h]==target
    assert (raw["verdict"][:,h]==1).all()
    assert (raw["direct"][:,h]==raw["center"][h]).all()
    pack=np.load(d/f"SSC_{seed}.npz")
    model=Replay(pack)
    s=base/"stream_calibration"/f"allcarry_SSC_{seed}_full"
    a=np.load(s/"source.npz")
    file=s/f"all_speaker_{sid}.npz"
    assert sha(file)==json.loads(file.with_suffix(".json").read_bytes())["data"]
    series=np.load(file)
    pos=np.flatnonzero(a["ids"]==target).item()
    end=np.flatnonzero(series["order"]==pos).item()
    begin=np.flatnonzero(series["restart"][:end+1])[-1]
    assert end-begin==f["depth"][k,j,h]
    sequence=series["order"][begin:end+1]
    assert len(np.unique(a["speaker"][sequence]))==1
    path=base.parent/"03_Deneyler"/"D11B_Yuksek_Dogruluk"/"ssc100_test.npy"
    assert sha(path)==json.loads((d/"frozen.json").read_bytes())[path.name]
    x=np.load(path,mmap_mode="r")
    init=torch.full((1,6,1024),.5,dtype=torch.float64)
    state=init.clone()
    maximum=0.
    for row in sequence:
        u=tensor(x[[a["ids"][row]]])
        score,state=model.call(u,state)
        maximum=max(maximum,float(np.max(abs(score.numpy()[0]-series["scores"][row]))))
        assert score.argmax(1).item()==series["pred"][row]
    assert maximum<1.e-9
    reset,_=model.call(u,init)
    assert reset.argmax(1).item()==raw["center"][h]!=score.argmax(1).item()
    reset_error=float(np.max(abs(reset.numpy()[0]-a["rounded"][pos])))
    assert reset_error<1.e-9
    def top2(g):
        return float(np.diff(np.sort(g.numpy()[0])[-2:]).item())
    summary=dict(exploratory=True,order_seed=sid,model_seed=seed,prior_commands=int(end-begin),
         reset_prefix_and_recorded_prefixes_passed=int((raw["verdict"][:,h]==1).sum()),
         total_prefixes=65,reset_margin=top2(reset),stream_margin=top2(score),
         reset_score_error=reset_error,max_stream_score_error=maximum,
         decision_changed=True,min_threshold_gap=model.mingap,near_thresholds=model.near)
    print(summary)
    (HERE/"miss_audit.json").write_text(json.dumps(summary,indent=2)+"\n",encoding="utf8")

if __name__=="__main__":
    if not __debug__:
        raise RuntimeError("Use assertions.")
    verify(Path(sys.argv[1]).resolve())
