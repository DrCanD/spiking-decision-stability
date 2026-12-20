"""Fixed D49 SSC mask construction. Array axes follow protocol.md."""
from pathlib import Path
import hashlib
import numpy as np

HERE = Path(__file__).resolve().parent
N = 498
MODELS = (42, 123, 999)
SEEDS = tuple(range(49001, 49006))
BUDGET = (0, 1536, 3072, 4608, 6144)
POLICIES = ("early", "late", "equal", "random", "validation")
D48 = "4e3f9c583b8721e4168520a90b99a9914bdff838ba6110b402e8266e84eaa598"

START_HASHES = (
    "fbdfb53e66f53c23549a895edc7ea44c35382929519e9c81bfca27d8f126217e",
    "944af016da06c01e13182bc710dedc3c3e80d60d80f3c372e628c311a570761a",
    "0976a4c187d84c24846d449075f82a4c078c3e48c0482f439fef58f92cbb5842",
)

def sha(path):
    with path.open("rb") as f:
        return hashlib.file_digest(f, "sha256").hexdigest()

def digest(a):
    return hashlib.sha256(a.tobytes()).hexdigest()

def anchors(a):
    return np.stack([a[p, b, 0] for p,b in ((0,0),(0,2),(1,2),(0,4))])

def ranking(pack, starts):
    assert starts.shape == (65, 6, 1024) and np.all(starts[0] == .5)
    assert np.all((starts >= 0) & (starts < 1))
    score = np.abs(starts[1:] - .5).mean(0)
    for j in range(6):
        w = pack[f"l{j+1}_0"] if j < 5 else pack["W"]
        norm = np.linalg.norm(w, axis=0)
        score[j] *= norm / norm.mean()
    assert np.isfinite(score).all()
    return np.argsort(-score.ravel(), kind="stable")

def masks(order):
    out = np.zeros((5, 5, 5, 6144), bool)
    assert np.array_equal(np.sort(order), np.arange(6144))
    for r, seed in enumerate(SEEDS):
        perm = np.random.default_rng(seed).permutation(6144)
        bylayer = np.stack([perm[perm//1024 == j] for j in range(6)])
        for k, ids in enumerate((bylayer.ravel(), bylayer[::-1].ravel(),
                                 bylayer.T.ravel(), perm, order)):
            for b, budget in enumerate(BUDGET):
                out[k,b,r,ids[:budget]] = True
    assert (out.sum(3) == np.array(BUDGET)[None,:,None]).all()
    assert (out[:,:-1] <= out[:,1:]).all()
    out = out.reshape(5,5,5,6,1024)
    assert (out[2].sum(-1) == np.array(BUDGET)[:,None,None]//6).all()
    assert out[0,2,:,:3].all() and out[1,2,:,3:].all()
    assert (out[4] == out[4,:,:1]).all()
    assert len(np.unique(out.reshape(-1,6144), axis=0)) == 57
    return out
