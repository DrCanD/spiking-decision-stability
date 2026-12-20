"""Extract anonymous D49 counts, outcomes and ordinal masks from private output."""
import os
for v in ("MKL_NUM_THREADS","OMP_NUM_THREADS","OPENBLAS_NUM_THREADS"):
    os.environ[v] = "1"
from pathlib import Path
import json
import sys
import numpy as np
from design import HERE, MODELS, N, digest, sha, masks, anchors

def run(base, out):
    if not __debug__:
        raise RuntimeError("Enable assertions")
    audit = json.loads((out/"audit.json").read_bytes())
    four = json.loads((out/"four/audit_four.json").read_bytes())
    audit["four"] = four
    direct = json.loads((out/"direct/audit_direct.json").read_bytes())
    assert direct["source"] == sha(HERE/"direct.py")
    audit["direct"] = direct
    assert all(sha(HERE/f)==h for f,h in audit["hashes"].items())
    assert four["source_hash"] == sha(HERE/"four.py")
    assert four["plan_hash"] == sha(HERE/"supplement.md")
    old = base/"D48_sequences/release/triples.npz"
    assert sha(old) == audit["d48b_hash"]
    oldpanel = np.load(old)["changed"]
    d = base/"D32/ssc"
    archive = []
    for i,seed in enumerate(MODELS):
        path = d/f"SSC_{seed}.npz"
        rec = audit["models"][i]
        assert sha(path) == rec["model_hash"]
        pack = np.load(path)
        expected = pack["rounded"].argmax(1)
        order = np.load(out/f"order_{seed}.npy")
        assert digest(order.astype("<i8")) == rec["order_hash"]
        mm = masks(order)
        assert digest(mm) == rec["masks_hash"]
        unique,rev = np.unique(mm.reshape(-1,6144),axis=0,return_inverse=True)
        raw = np.load(out/f"raw_{seed}.npz")
        assert np.array_equal(rev.reshape(5,5,5),raw["rev"])
        prediction = raw["pred"]
        assert prediction.shape == (57,N) and prediction.min()>=0 and prediction.max()<35
        changed = prediction != expected
        correct = prediction == pack["labels"]
        assert np.array_equal(anchors(changed[raw["rev"]]),oldpanel[:,i])
        errors = np.concatenate([np.load(out/f"four/four_{seed}.npy"),raw["err"]],axis=2)
        # Only the first-layer mask can change the first-layer counts.
        first,idx,inv = np.unique(unique[:,:1024],axis=0,return_index=True,return_inverse=True)
        assert np.array_equal(first[inv],unique[:,:1024])
        assert np.allclose(errors[idx][inv],errors,rtol=0,atol=1e-13)
        archive.append(dict(order=order.astype("<u2"),changed=changed,correct=correct,
                            errors=errors[idx]))
    panel = {key:np.stack([a[key] for a in archive]) for key in archive[0]}
    np.savez_compressed(HERE/"panel.npz",**panel)
    audit["panel_digest"] = {k:digest(v) for k,v in panel.items()}
    audit["d48b_digest"] = digest(oldpanel)
    (HERE/"audit.json").write_bytes((json.dumps(audit,indent=2)+"\n").encode())
    print("Anonymous panel", {k:v.shape for k,v in panel.items()})

if __name__ == "__main__":
    run(*(Path(arg).resolve() for arg in sys.argv[1:]))
