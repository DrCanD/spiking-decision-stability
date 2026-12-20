"""Independent summary checks using only the released panel and CSVs."""
import csv
from fractions import Fraction as Fr
import math
from pathlib import Path
import numpy as np

R = Path(__file__).resolve().parent
def rows(name):
    with (R / "tables" / (name + ".csv")).open(encoding="utf8") as f:
        return list(csv.DictReader(f))

def verify():
    if not __debug__:
        raise RuntimeError("Run with assertions enabled.")
    data = np.load(R / "panel.npz", allow_pickle=False)
    B, D = data["family"][1:], data["matched"]
    g = ~data["family"][0]
    assert B.shape == D.shape == (64,1494) and np.all(B >= D)
    assert len(rows("primary_histories")) == 32
    ok = g & (B[:32].sum(0) == 0)
    assert ok.sum() == 947
    for i, row in enumerate(rows("primary_histories"), 32):
        assert int(row["held_context"]) == i+1
        assert int(row["family_fail"]) == B[i,ok].sum()
        assert int(row["matched_fail"]) == D[i,ok].sum()
    print("All 32 primary held-out contexts agree.")
    for rev in (False, True):
        seen, other = (range(32,64),range(32)) if rev else (range(32),range(32,64))
        direction = "reverse" if rev else "forward"
        cases = set(range(1494))
        family = {j for j in cases if not g[j] or any(B[i,j] for i in seen)}
        direct = {j for j in cases if any(D[i,j] for i in seen)}
        assert direct <= family
        groups = dict(family=family,matched=direct)
        for name in ("reset_gap", "mf_gap"):
            values = data[name]
            for base in (set(),direct):
                order = sorted(cases-base, key=lambda j: (values[j],j))
                groups[("matched+" if base else "")+name] = base | set(order[:len(family)-len(base)])
        for row in rows("comparisons"):
            if row["split"] != direction or row["budget"] != "pooled":
                continue
            selected = groups[row["rule"]]
            held = (D if row["outcome"] == "matched" else B)[other,:]
            if row["unit"] == "targets":
                held = held.max(0,keepdims=True)
            assert len(selected) == int(row["flagged"])
            assert held[:,list(selected)].sum() == int(row["caught"])
            assert held[:,list(cases-selected)].sum() == int(row["missed"])
    print("Independent set and tuple ranking agrees on both directions.")
    b, m = B.sum(0).tolist(), D.sum(0).tolist()
    for row in rows("exact_fractions"):
        k = int(row["k"])
        # Successive draws without replacement, no binomial coefficients.
        p = [math.prod(Fr(max(0,64-j-h),64-j) for j in range(k)) for h in range(65)]
        fp = [p[h] if v else Fr(0) for h,v in zip(b,g)]
        dp = [p[h] for h in m]
        for key, probs in (("family_pass",fp),("matched_pass",dp)):
            assert sum(probs)/1494 == Fr(row[key])
        for key,probs,counts in [("family_joint_possible",fp,b),("family_joint_matched",fp,m),("matched_joint_matched",dp,m)]:
            joint = sum(x*n for x,n in zip(probs,counts))/(1494*(64-k))
            assert joint == Fr(row[key]) and joint <= Fr(1,k+1)
    print("Independent sequential sampling fractions agree for all five k values.")
    print("All audit checks passed.")

if __name__ == "__main__":
    verify()
