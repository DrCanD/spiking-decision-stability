"""Rebuild the anonymous D42 input from the checked local D32 SSC archive."""
import hashlib
import json
from pathlib import Path
import numpy as np

ROOT = Path(__file__).resolve().parent
SEEDS = [42, 123, 999]
N = 498
M = 64
NT = N * len(SEEDS)

def digest(path):
    return hashlib.sha256(path.read_bytes()).hexdigest()

def read_archive(src):
    assert __debug__, "Assertions are required"
    checksums = json.loads((src / "checksums.json").read_bytes())
    hashes = {}
    def read(key):
        p = src / key
        sha = digest(p)
        assert checksums[key] == sha, key
        hashes[key] = sha
        return p
    frozen = json.loads(read("frozen.json").read_bytes())
    def checked(key):
        p = read(key)
        assert hashes[key] == frozen[key], key
        return p
    checked("PROTOCOL.md")
    personfile = src.parents[2] / "03_Deneyler" / "D11B_Yuksek_Dogruluk" / "ssc_kisi_kayitlari.npz"
    hashes[personfile.name] = digest(personfile)
    assert hashes[personfile.name] == frozen[personfile.name]
    speakers = np.load(personfile)
    panel = np.load(checked("panel.npz"))
    cal, test = speakers["cal_speaker"], speakers["test_speaker"]
    assert not len(np.intersect1d(cal, test))
    rng = np.random.default_rng(32032026)
    vi = np.array([rng.choice(np.flatnonzero(cal == sp)) for sp in rng.permutation(np.unique(cal))[:M]])
    rng = np.random.default_rng(72501)
    ti = np.sort([rng.choice(np.flatnonzero(test == sp)) for sp in np.unique(test)])
    assert np.array_equal(vi, panel["val_id"])
    assert np.array_equal(ti, panel["test_id"])
    assert np.array_equal(np.searchsorted(np.unique(cal), cal[vi]), panel["val_sp"]) and len(np.unique(cal[vi])) == M
    assert np.array_equal(np.searchsorted(np.unique(test), test[ti]), panel["test_sp"]) and len(np.unique(test[ti])) == N
    family, direct, reset_gap, mf_gap = [], [], [], []
    def gap(scores):
        two = np.sort(scores, axis=1)[:, -2:]
        return two[:, 1] - two[:, 0]
    for seed in SEEDS:
        run = f"main/SSC_{seed}/"
        a = np.load(checked(f"SSC_{seed}.npz"))
        b = np.load(read(run + "raw.npz"))
        report = json.loads(read(run + "run.json").read_bytes())
        validation = json.loads(read(run + "validation.json").read_bytes())
        assert report["seed"] == seed and report["contexts"] == M and report["n"] == N
        assert report["raw_sha"] == hashes[run + "raw.npz"]
        assert report["protocol"] == frozen["PROTOCOL.md"]
        assert validation["other_strict_winner"] == 0 and validation["max_matched_score_error"] == 0
        assert np.array_equal(b["id"], ti) and np.array_equal(a["id"], ti)
        assert np.array_equal(b["sp"], panel["test_sp"])
        assert np.array_equal(b["direct"], b["scores"].argmax(-1))
        assert np.array_equal(b["direct"][0], b["center"])
        assert np.array_equal(b["center"], a["rounded"].argmax(1))
        assert np.array_equal(b["mf"], a["mf"].argmax(1))
        assert np.array_equal(b["scores"][0], a["rounded"])
        assert np.all(np.diff(np.sort(b["scores"], axis=-1)[..., -2:], axis=-1) > 0)
        mismatch = b["direct"] != b["center"]
        # A matched change is itself a witness against reset, regardless of
        # what was verified for the other reference class in the D32 logs.
        verdict = np.where(mismatch, -1, b["verdict"])
        assert np.all(np.abs(verdict) == 1)
        family.append(verdict < 0)
        direct.append(mismatch[1:])
        reset_gap.append(gap(a["rounded"]))
        mf_gap.append(gap(a["mf"]))
    F, D = np.concatenate(family, axis=1), np.concatenate(direct, axis=1)
    assert F.shape == (M + 1, NT) and D.shape == (M, NT)
    assert not (D & ~F[1:]).any()
    assert (~F[0]).sum() == 1114 and (~F.any(0)).sum() == 921 and D.any(0).sum() == 325
    data = dict(family=F, matched=D, reset_gap=np.concatenate(reset_gap), mf_gap=np.concatenate(mf_gap))
    np.savez_compressed(ROOT / "panel.npz", **data)
    (ROOT / "sources.json").write_text(json.dumps(hashes, indent=2, sort_keys=True) + "\n", encoding="utf-8")
    return data

if __name__ == "__main__":
    import sys
    read_archive(Path(sys.argv[1]).resolve())
    print("Source checks passed.")
