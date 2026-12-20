"""Recompute the matched KV260 results from the public group table alone."""
import argparse
import csv
import hashlib
import io
import json
import math
from pathlib import Path

import numpy as np


SHA256 = "595b6139fe5697937e6a5d6a967e38bda5f2c81c7232a3b0c46c0bbe94ffcfb2"
POLICY = {0: "reset_both", 2: "reset_first", 4: "reset_last", 3: "retain_both"}
ORDERS = ((0, 2, 3, 4), (2, 4, 0, 3), (4, 3, 2, 0), (3, 0, 4, 2))
CONTRASTS = ((2, 4), (2, 0), (4, 0), (3, 0), (2, 3))
DIRECT = ("first_last_disagreements", "first_only_correct",
          "last_only_correct", "both_wrong_different")
SEED, DRAWS, GROUPS = 51003, 10_000, 28


def require(condition, description):
    if not condition:
        raise ValueError(description)


def read_table(path):
    raw = path.read_bytes()
    require(hashlib.sha256(raw).hexdigest() == SHA256, "Unexpected source table digest")
    table = list(csv.DictReader(io.StringIO(raw.decode("ascii"))))
    require(len(table) == GROUPS * len(POLICY), "Incomplete table")
    rows = {}
    for i, row in enumerate(table):
        g, j = divmod(i, 4)
        p = ORDERS[g % 4][j]
        require((int(row["group"]), int(row["position"]), int(row["phase"]), row["policy"])
                == (g, j + 1, p, POLICY[p]), f"Incorrect policy order at row {i + 1}")
        require(all((row[key] != "") == (p == 2) for key in DIRECT),
                f"Direct comparison must appear once in group {g}")
        values = {k: int(v) if v.isdigit() else float(v)
                  for k, v in row.items() if v and k != "policy"}
        n = values["n_recordings"]
        require(n == (66 if g < 20 else 65), f"Wrong group size in group {g}")
        require(0 <= values["correct"] <= n and 0 <= values["changed_vs_reset"] < n,
                f"Invalid decision count in group {g}")
        if j:
            prev = rows[g, ORDERS[g % 4][j - 1]]
            for unit in ("ns", "w"):
                require(prev["idle_after_" + unit] == values["idle_before_" + unit],
                        f"Inconsistent shared idle window in group {g}")
        rows[g, p] = values
    return rows


def validation(rows):
    totals = {}
    for g in range(GROUPS):
        reset, first, last = (rows[g, p] for p in (0, 2, 4))
        require(reset["changed_vs_reset"] == 0, "Inconsistent reset reference")
        for p in POLICY:
            r = rows[g, p]
            require(abs(r["correct"] - reset["correct"]) <= r["changed_vs_reset"],
                    "Change in correctness exceeds decision changes")
        d, f, l, w = (first[key] for key in DIRECT)
        a, b = first["changed_vs_reset"], last["changed_vs_reset"]
        require(min(f, l, w) >= 0 and d == f + l + w, "Disagreement partition")
        require(abs(a - b) <= d <= min(a + b, first["n_recordings"] - 1),
                "Inconsistent disagreement counts")
        require(first["correct"] - last["correct"] == f - l, "Paired accuracy mismatch")
    for p, label in POLICY.items():
        totals[label] = {key: sum(rows[g, p][key] for g in range(GROUPS))
                         for key in ("n_recordings", "correct", "changed_vs_reset")}
    paired = {key: sum(rows[g, 2][key] for g in range(GROUPS)) for key in DIRECT}
    paired["n_recordings"] = totals[POLICY[2]]["n_recordings"]
    paired["fraction"] = paired[DIRECT[0]] / paired["n_recordings"]
    return totals, paired


def measures(r):
    # Express all midpoints relative to the end of the previous idle window.
    start = r["before_to_active_ns"]
    dt, n = r["active_ns"], r["active_items"]
    cycles, hz = r["cycles"], r["clock_hz"]
    require((r["warmup_passes"], r["active_passes"]) == (48, 256), "Pass count")
    require(n == r["n_recordings"] * 256, "Presentation count")
    require(hz == 99_999_999 and cycles > 0 and dt >= 25e9, "Time base")
    require(abs(dt - cycles * 1e9 / hz) <= max(1e8, 0.005 * dt), "Clock mismatch")
    require(min(r["idle_before_ns"], r["idle_after_ns"]) >= 15e9, "Idle duration")
    require(start >= 4e9 and r["active_to_after_ns"] >= 1e9, "Inter-window gap")
    require(r["active_samples"] >= 2, "Missing active samples")
    t_pre = -r["idle_before_ns"] / 2
    t_mid = start + dt / 2
    t_post = start + dt + r["active_to_after_ns"] + r["idle_after_ns"] / 2
    active, pre, post = r["active_w"], r["idle_before_w"], r["idle_after_w"]
    require(min(active, pre, post) > 0, "Nonpositive power")
    idle = (pre * (t_post - t_mid) + post * (t_mid - t_pre)) / (t_post - t_pre)
    simple = (pre + post) / 2
    us = dt / (1000 * n)
    calculated = dict(idle_interpolated_w=idle, gross_uj_per_item=active * us,
                      net_uj_per_item=(active - idle) * us, cycles_per_item=cycles / n,
                      pl_ms_per_item=1000 * cycles / (hz * n), wall_ms_per_item=us / 1000)
    for key, value in calculated.items():
        require(math.isclose(r[key], value, rel_tol=1e-12, abs_tol=1e-10),
                f"Inconsistent {key} in group {r['group']}, phase {r['phase']}")
    calculated.update(net_simple_uj_per_item=(active - simple) * us,
                      active_w=active, idle_simple_w=simple, items_per_s=1e6 / us,
                      validation_accuracy=r["correct"] / r["n_recordings"],
                      validation_change_fraction=r["changed_vs_reset"] / r["n_recordings"])
    return calculated


def analyze(rows):
    totals, paired = validation(rows)
    metrics = {key: measures(row) for key, row in rows.items()}
    labels = tuple(metrics[0, 0])
    groups = np.arange(GROUPS)
    sizes = np.array([rows[g, 0]["n_recordings"] for g in groups])
    # Each row gives multiplicities of the same 28 groups for every metric and policy.
    draws = np.random.Generator(np.random.PCG64(SEED)).integers(GROUPS, size=(DRAWS, GROUPS))
    multiplicity = np.zeros((DRAWS, GROUPS), dtype=int)
    np.add.at(multiplicity, (np.arange(DRAWS)[:, None], draws), 1)
    weights = multiplicity * sizes
    proportions = weights / weights.sum(axis=1, keepdims=True)

    def estimates(matrix, earlier=None):
        mean = np.average(matrix, axis=0, weights=sizes)
        low, high = np.quantile(proportions @ matrix, [0.025, 0.975], axis=0)
        out = {k: dict(mean=float(m), lo95=float(a), hi95=float(b))
               for k, m, a, b in zip(labels, mean, low, high)}
        if earlier is not None:
            for name, selected in (("left_first", earlier), ("right_first", ~earlier),
                                   ("first_half", groups < 14), ("second_half", groups >= 14)):
                subset = np.average(matrix[selected], axis=0, weights=sizes[selected])
                for key, item in zip(labels, subset):
                    out[key][name] = float(item)
            for key, count in zip(labels, (matrix < 0).sum(axis=0)):
                out[key]["negative_groups"] = int(count)
        return out

    by_policy = {p: np.array([[metrics[g, p][k] for k in labels] for g in groups])
                 for p in POLICY}
    phases = {POLICY[p]: estimates(values) for p, values in by_policy.items()}
    contrasts = {}
    for a, b in CONTRASTS:
        earlier = np.array([rows[g, a]["position"] < rows[g, b]["position"] for g in groups])
        contrasts[f"{a}_minus_{b}"] = estimates(by_policy[a] - by_policy[b], earlier)
    return dict(groups=GROUPS, draws=DRAWS, seed=SEED, decisions=totals,
                direct_first_vs_last=paired, policies=phases, contrasts=contrasts,
                active_items=sum(r["active_items"] for r in rows.values()))


def main():
    base = Path(__file__).resolve().parent.parent
    data = Path("source_data/kv260_reset_policies.csv")
    default = base / data
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("csv", type=Path, nargs="?", default=default)
    parser.add_argument("--json", action="store_true", help="print the complete numeric analysis")
    args = parser.parse_args()
    result = analyze(read_table(args.csv))
    if args.json:
        print(json.dumps(result, indent=2, allow_nan=False))
        return
    for policy, data in result["decisions"].items():
        print(policy, data)
    print("Direct first versus last", result["direct_first_vs_last"])
    print("Active presentations", result["active_items"])
    print("Mean and 95% matched-group interval")
    for key, item in result["contrasts"]["2_minus_4"].items():
        print(f"{key:30} {item['mean']:14.7f}  [{item['lo95']:.7f}, {item['hi95']:.7f}]")
    net = result["contrasts"]["2_minus_4"]["net_uj_per_item"]
    print("First minus last, net microjoules per item")
    for key in ("left_first", "right_first", "first_half", "second_half", "negative_groups"):
        print(key, net[key])


if __name__ == "__main__":
    main()
