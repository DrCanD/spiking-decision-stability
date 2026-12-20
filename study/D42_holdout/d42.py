"""Retrospective analysis of the de-identified D32 SSC panel, Python 3.10+."""
import argparse
import csv
from fractions import Fraction
import io
from math import comb
import os
import sys

for name in ("OPENBLAS_NUM_THREADS", "MKL_NUM_THREADS", "OMP_NUM_THREADS"):
    os.environ[name] = "1"
import numpy as np
from extract import ROOT, N, M, NT, SEEDS

K = (1, 4, 16, 32, 63)
QUANTILES = (0.025, 0.975)
TABLES = ROOT / "tables"

def pct(num, den):
    return float(100 * num / den) if den else ""

def select(family, matched, gaps, stratified):
    # Inputs are the training panel only. Row zero of family is reset.
    flagged = family.any(0)
    changed = matched.any(0)
    assert not (changed & ~flagged).any()
    lists = dict(family=flagged, matched=changed)
    blocks = np.arange(NT).reshape(-1, N if stratified else NT)
    for name, scores in gaps.items():
        for plus in (False, True):
            mask = changed.copy() if plus else np.zeros(NT, bool)
            for block in blocks:
                candidates = block[~mask[block]]
                size = int(flagged[block].sum() - mask[block].sum())
                order = np.argsort(scores[candidates], kind="stable")
                mask[candidates[order[:size]]] = True
                assert mask[block].sum() == flagged[block].sum()
            lists[("matched+" if plus else "") + name] = mask
    return lists

def stats(mask, ref, exposed, repeats):
    # exposed contains either counts across contexts or a per-target indicator.
    total, picked = int(exposed.sum()), int(mask.sum())
    caught = int(exposed[mask].sum())
    missed = total - caught
    extra = int(exposed[ref & ~mask].sum())
    lost = int(exposed[~ref & mask].sum())
    assert extra - lost == int(exposed[ref].sum()) - caught
    return dict(flagged=picked, retained=NT-picked, retained_pct=pct(NT-picked, NT),
                affected=total, caught=caught, missed=missed,
                recall_pct=pct(caught, total), precision_pct=pct(caught, picked*repeats),
                miss_retained_pct=pct(missed, (NT-picked)*repeats),
                joint_miss_pct=pct(missed, NT*repeats), both_miss=int(exposed[~ref & ~mask].sum()),
                family_only_catches=extra, rule_only_catches=lost,
                family_recall_advantage_pp=pct(extra-lost, total))

def ordered(F, D):
    by_context, by_split = [], []
    for k, reverse in [(k, False) for k in K] + [(32, True)]:
        order = np.arange(M) if not reverse else np.r_[32:64, 0:32]
        seen, other = order[:k], order[k:]
        passed = ~(F[0] | F[1:][seen].any(0))
        n = int(passed.sum())
        f, d = F[1:][other][:, passed], D[other][:, passed]
        assert (f.any(0)).sum() + int((~F.any(0)).sum()) == n
        tag = dict(direction="reverse" if reverse else "forward", k=k, retained=n)
        for j, i in enumerate(other):
            counts = dict(tag, held_context=int(i)+1)
            for name, x in [("family", f), ("matched", d)]:
                nfail = int(x[j].sum())
                counts[name+"_fail"] = nfail
                counts[name+"_retained_pct"] = pct(nfail, n)
                counts[name+"_joint_pct"] = pct(nfail, NT)
            by_context.append(counts)
        summary = dict(tag, retained_pct=pct(n, NT), held_count=M-k, retained_pairs=n*(M-k), all_pairs=NT*(M-k))
        for name, x in [("family", f), ("matched", d)]:
            nfail = int(x.sum())
            ntarget = int(x.any(0).sum())
            summary[name+"_fail_pairs"] = nfail
            summary[name+"_retained_pair_pct"] = pct(nfail, n*(M-k))
            summary[name+"_joint_pair_pct"] = pct(nfail, NT*(M-k))
            summary[name+"_targets"] = ntarget
            summary[name+"_retained_target_pct"] = pct(ntarget, n)
            summary[name+"_joint_target_pct"] = pct(ntarget, NT)
            summary[name+"_min_per_history"] = int(x.sum(1).min())
            summary[name+"_max_per_history"] = int(x.sum(1).max())
        by_split.append(summary)
    return by_context, by_split

def exact(F, D):
    g = (~F[0]).astype(int).tolist()
    b = F[1:].sum(0).tolist()
    m = D.sum(0).tolist()
    assert all(u >= v for u, v in zip(b, m))
    rows, probabilities = [], []
    for k in K:
        # All pass and miss counts are integers until final division.
        ways = [comb(M-h, k) for h in range(M+1)]
        A = sum(s*ways[h] for s,h in zip(g,b))
        B = sum(s*ways[h]*h for s,h in zip(g,b))
        C = sum(s*ways[h]*r for s,h,r in zip(g,b,m))
        E = sum(ways[r] for r in m)
        L = sum(ways[r]*r for r in m)
        T = NT*ways[0]
        U = T*(M-k)
        assert 0 <= C <= B <= U and C <= L
        # Max over all possible counts of adverse contexts for a target.
        worst = max(ways[h]*h for h in range(M+1))
        assert max(B,L) <= NT*worst and worst*(k+1) <= ways[0]*(M-k)
        parts = dict(family_pass=Fraction(A,T), family_joint_possible=Fraction(B,U),
                     family_joint_matched=Fraction(C,U), matched_pass=Fraction(E,T),
                     matched_joint_matched=Fraction(L,U),
                     family_given_pass_possible=Fraction(B,A*(M-k)),
                     family_given_pass_matched=Fraction(C,A*(M-k)),
                     matched_given_pass_matched=Fraction(L,E*(M-k)),
                     finite_max=Fraction(worst,ways[0]*(M-k)), symmetry_bound=Fraction(1,k+1))
        rows.append(dict(k=k, **{key+"_pct": float(100*val) for key, val in parts.items()}))
        probabilities.append(dict(k=k, **{key: str(val) for key, val in parts.items()}))
    return rows, probabilities

def endpoints(F, D, held):
    for name, x in [("matched", D), ("family", F[1:])]:
        n = x[held].sum(0)
        yield name, "targets", (n > 0).astype(int), 1
        yield name, "pairs", n, len(held)

def bootstrap_weights():
    # Identical draws for all rules, directions and outcomes. One column per speaker.
    return np.random.default_rng(420032).multinomial(N, np.full(N, 1/N), size=20000).astype(float)

def intervals(weights, masks, events, repeats):
    # Reduce the 3-network clusters to 498 columns before drawing. Lists fixed.
    names = list(masks)
    def sample(v):
        return weights @ v.reshape(len(v), len(SEEDS), N).sum(1).T.astype(float)
    flagged = np.stack(list(masks.values())).astype(int)
    all_events = sample(events[None, :])
    caught = sample(flagged * events)
    retained = NT - sample(flagged)
    recall = 100 * caught / all_events
    fields = dict(recall=recall, family_recall_advantage=recall[:, :1]-recall,
                  miss_retained=100*(all_events-caught)/(retained*repeats),
                  joint_miss=100*(all_events-caught)/(NT*repeats))
    out = {name: {} for name in names}
    for metric, arr in fields.items():
        assert np.isfinite(arr).all()
        lo, hi = np.quantile(arr, QUANTILES, axis=0)
        for j, name in enumerate(names):
            out[name][metric+"_lo"] = lo[j]
            out[name][metric+"_hi"] = hi[j]
    return out

def compare(F, D, gaps):
    rng = np.random.default_rng(420064)
    orders = [("forward", np.arange(M)), ("reverse", np.r_[32:64, 0:32])]
    orders += [(f"random_{j+1:03}", rng.permutation(M)) for j in range(100)]
    weights = bootstrap_weights()
    metrics, bands, sensitivity, index = [], [], {}, []
    for i, (split, order) in enumerate(orders):
        seen, held = order[:32], order[32:]
        assert not np.intersect1d(seen, held).size and len(np.unique(order)) == M
        index.append(dict(split=split, development_1based=" ".join(map(str, seen+1))))
        for strat in (False, True):
            budget = "per_seed" if strat else "pooled"
            lists = select(F[np.r_[0, seen+1]], D[seen], gaps, strat)
            for outcome, unit, events, repeats in endpoints(F, D, held):
                if i < 2:
                    ci = intervals(weights, lists, events, repeats)
                for name, mask in lists.items():
                    row = stats(mask, lists["family"], events, repeats)
                    tag = dict(split=split, budget=budget, outcome=outcome, unit=unit, rule=name)
                    if i < 2:
                        metrics.append(dict(tag, **row))
                        bands.append(dict(tag, **ci[name]))
                    else:
                        key = (budget, outcome, unit, name)
                        sensitivity.setdefault(key, []).append([row[c] for c in
                            ("retained", "missed", "recall_pct", "family_recall_advantage_pp")])
    summaries = []
    for (budget, outcome, unit, rule), v in sensitivity.items():
        vals = np.asarray(v)
        row = dict(budget=budget, outcome=outcome, unit=unit, rule=rule)
        for col, var in enumerate(("retained", "missed", "recall_pct", "advantage_pp")):
            for q, z in zip(("min","q1","median","q3","max"), np.quantile(vals[:,col], (0,.25,.5,.75,1))):
                row[var+"_"+q] = z
        row.update(family_higher=int((vals[:,3] > 0).sum()), tied=int((vals[:,3] == 0).sum()),
                   family_lower=int((vals[:,3] < 0).sum()))
        summaries.append(row)
    return metrics, bands, summaries, index

def render(rows):
    out = io.StringIO()
    writer = csv.DictWriter(out, fieldnames=list(rows[0]), lineterminator="\n")
    writer.writeheader()
    for row in rows:
        writer.writerow({k: format(v, ".10f") if isinstance(v, (float,np.floating)) else v for k,v in row.items()})
    return out.getvalue().encode()

def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--write", action="store_true", help="write the tables instead of comparing to the release")
    args = parser.parse_args()
    if not __debug__:
        raise RuntimeError("Run with assertions enabled.")
    with np.load(ROOT / "panel.npz", allow_pickle=False) as a:
        F, D = a["family"], a["matched"]
        gaps = {key: a[key] for key in ("reset_gap","mf_gap")}
    assert F.shape == (M+1,NT) and D.shape == (M,NT) and F.dtype == D.dtype == bool
    assert all(x.shape == (NT,) and np.isfinite(x).all() and (x>=0).all() for x in gaps.values())
    assert not (D & ~F[1:]).any()
    assert (~F[0]).sum() == 1114 and (~F.any(0)).sum() == 921 and D.any(0).sum() == 325
    by_context, by_split = ordered(F,D)
    rates, fractions = exact(F,D)
    comparisons, ci, sensitivity, index = compare(F,D,gaps)
    primary = [r for r in by_context if r["direction"] == "forward" and r["k"] == 32]
    assert len(primary) == 32
    data = dict(primary_histories=primary, ordered_histories=by_context, ordered=by_split,
                exact_pct=rates, exact_fractions=fractions, comparisons=comparisons,
                paired_intervals=ci, sensitivity=sensitivity, splits=index)
    if args.write:
        TABLES.mkdir(exist_ok=True)
    for key, rows in data.items():
        content = render(rows)
        dest = TABLES / (key+".csv")
        if args.write:
            dest.write_bytes(content)
        else:
            assert dest.read_bytes() == content, key
    print("Wrote" if args.write else "Verified", len(data), "tables.")
    print("Python", sys.version.split()[0], "NumPy", np.__version__)

if __name__ == "__main__":
    main()
