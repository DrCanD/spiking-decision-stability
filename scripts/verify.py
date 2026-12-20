"""Check the published results offline in a temporary copy of study/."""
import argparse
import csv
import hashlib
import importlib.util
import json
import os
from pathlib import Path
import subprocess
import sys
import tempfile
import time


STUDY = Path(__file__).resolve().parents[1] / "study"
TABLES = ("check_tables.py", ".")
RESET = ("D51_reset/check.py", "--json")
QUICK = (TABLES, RESET)
FULL = QUICK + (
    ("D40_detection/check.py",),
    ("D41_training/check.py",),
    ("D42_holdout/d42.py",),
    ("D42_holdout/audit.py",),
    ("D48_sequences/check.py",),
    ("D48_count/check.py",),
    ("D49_phone/check.py",),
    ("D49_phone/check_secondary.py",),
    ("D49_phone/plotdata.py", "../regenerated/fig4.csv"),
    ("D49_speech/check.py",),
    ("D50_audio/check.py",),
    ("paired_evidence/paired_checks.py",),
    ("paired_evidence/grid_support/check_states.py",),
    ("figure_replay/replay.py", "../regenerated"),
)


def require(ok, message):
    if not ok:
        raise ValueError(message)


def copy_study(dest):
    """Only copy local files covered by the top-level SHA-256 manifest."""
    manifest = STUDY / "checksums.sha256"
    expected = {}
    for line in manifest.read_text(encoding="utf-8").splitlines():
        digest, name = line.split("  ", 1)
        require(name not in expected, f"Duplicate checksum for {name}")
        expected[name] = digest

    # Build paths from files on disk, never from paths supplied by a manifest.
    for path in STUDY.rglob("*"):
        rel = path.relative_to(STUDY)
        require(not path.is_symlink(), f"Unexpected symbolic link in study/{rel}")
        if not path.is_file() or path == manifest or "__pycache__" in rel.parts:
            continue
        name = rel.as_posix()
        require(name in expected, f"Unlisted file in study/{name}")
        contents = path.read_bytes()
        require(hashlib.sha256(contents).hexdigest() == expected.pop(name),
                f"SHA-256 mismatch in study/{name}. Check for line-ending conversions.")
        target = dest / rel
        target.parent.mkdir(parents=True, exist_ok=True)
        target.write_bytes(contents)
    if expected:
        raise ValueError(f"Missing file in study/{min(expected)}")


def run(root, command):
    script, *args = command
    path = root / script
    # Some checks import sibling modules and use assertions. Keep their script
    # directory on sys.path and ignore inherited PYTHONPATH and PYTHONOPTIMIZE.
    result = subprocess.run(
        [sys.executable, "-E", "-B", "-X", "utf8", path.name, *args],
        cwd=path.parent,
        env=dict(os.environ, OPENBLAS_NUM_THREADS="1", OMP_NUM_THREADS="1",
                 MKL_NUM_THREADS="1"),
        capture_output=True, encoding="utf-8", errors="replace",
    )
    if result.returncode:
        raise ValueError(f"{script} exited with code {result.returncode}\n"
                         f"{result.stdout}{result.stderr}".rstrip())
    return result.stdout


def table(path, **filters):
    with path.open(encoding="utf-8-sig", newline="") as data:
        return [r for r in csv.DictReader(data) if all(r[k] == v for k, v in filters.items())]


def speech_summary(root):
    """Recompute the mixed-order result across three networks and three orders."""
    rows = table(root / "source_data/ssc_carry_orders.csv", level="all", order="mixed")

    def total(field):
        return sum(int(r[field]) for r in rows)

    n = total("exposures")
    changed = total("changed_from_center")
    difference = total("correct") - total("center_correct")
    require((len(rows), n, changed, difference) == (9, 183_438, 10_765, -13),
            "The pooled SSC counts disagree with the article")
    require(difference == total("gained") - total("lost"), "SSC gains and losses disagree")
    print(f"  SSC mixed orders: {changed}/{n} decisions changed ({100*changed/n:.2f}%). "
          f"Accuracy changed by {100*difference/n:+.3f} percentage points.")


def reversal_summary(root):
    data = root / "source_data"
    replay, = table(data / "cifar_pc_replay.csv", mode="tf")
    images = int(replay["negative"])
    require(images == int(replay["fp32_verified"]) == int(replay["same_class_as_ideal"]) == 424,
            "CIFAR-10 reversal counts disagree")
    changes = table(data / "kv260_physical_changes.csv")
    free = {r["recording"] for r in changes if r["group"] == "free_count"}
    fixed = {r["recording"] for r in changes if r["group"] == "fixed_count"}
    require(len(free) == 194 and len(fixed) == 118 and fixed <= free,
            "SHD reversal counts disagree")
    print(f"  Reproduced reversals in the recorded tests: {images} images and {len(free)} "
          f"spoken digits, including {len(fixed)} digits with fixed spike counts.")


def motion_summary(root):
    # Resetting 16 of 64 counters spends 25% of the available budget. The
    # 'early' policy draws at random within the first layer, unlike 'random'.
    rows = table(root / "D49_phone/subjects.csv", view="detected", reset_pct="25")

    def rate(policy):
        group = [r for r in rows if r["policy"] == policy]
        n = sum(float(r["windows"]) for r in group)
        require(len(group) == 9 and n == 5920, f"Unexpected HAPT sample for {policy}")
        return round(100 * sum(float(r["changes"]) for r in group) / n, 2)

    scored, random = rate("sensitivity"), rate("early")
    require((scored, random) == (6.35, 11.99), "HAPT disagreement rates differ from the article")
    print(f"  HAPT, 16 resets in the first layer: {scored:.2f}% differed from full reset "
          f"with score sensitivity, {random:.2f}% with random selection.")


def reset_summary(report):
    """Check the direct comparison and the primary matched-group interval."""
    pair = report["direct_first_vs_last"]
    a, b = (report["decisions"][f"reset_{layer}"]["correct"] for layer in ("first", "last"))
    n, changed = pair["n_recordings"], pair["first_last_disagreements"]
    require((a, b, n, changed) == (1531, 1531, 1840, 12), "D51 decision totals disagree")
    net = report["contrasts"]["2_minus_4"]["net_uj_per_item"]
    mean, low, high = (round(net[key], 3) for key in ("mean", "lo95", "hi95"))
    require((mean, low, high) == (-1.296, -3.069, 0.289), "D51 net energy interval disagrees")
    print(f"  D51 on KV260: each layer choice gave {a}/{n} correct. "
          f"Labels differed on {changed}/{n} recordings ({100*changed/n:.2f}%).")
    print(f"  First minus last reset: {mean:.3f} microjoules per presentation, "
          f"95% interval [{low:.3f}, {high:+.3f}] across {report['groups']} groups.")


def check_figures(root):
    for name in ("fig1.csv", "fig1_example.csv", "fig4.csv", "fig5.csv", "fig5_raster.csv"):
        actual = (root / "regenerated" / name).read_bytes()
        require(actual == (root / "figures" / name).read_bytes(),
                f"Regenerated figure table differs from figures/{name}")
    print("  Five regenerated CSV files match the data for Figures 1, 3c-e and 4.")


def verify(full):
    if sys.version_info < (3, 11):
        raise ValueError("Verification requires Python 3.11 or later")
    if importlib.util.find_spec("numpy") is None:
        raise ValueError("NumPy is missing. Run python -m pip install -r requirements.txt")
    checks = FULL if full else QUICK
    start = time.perf_counter()
    with tempfile.TemporaryDirectory(prefix="spiking-") as tmp:
        root = Path(tmp).resolve()
        copy_study(root)
        print("Verified study/checksums.sha256.")
        if full:
            (root / "regenerated").mkdir()
        for i, command in enumerate(checks, 1):
            print(f"[{i:2}/{len(checks)}] {command[0]}", flush=True)
            output = run(root, command)
            if command == TABLES:
                speech_summary(root)
                reversal_summary(root)
                motion_summary(root)
            elif command == RESET:
                reset_summary(json.loads(output))
        if full:
            check_figures(root)
    print(f"Passed {len(checks)} checks in {time.perf_counter() - start:.1f} s.")


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--full", action="store_true",
                        help="run all 16 checks and compare the regenerated figure tables")
    try:
        verify(parser.parse_args().full)
    except (OSError, ValueError, KeyError, csv.Error) as exc:
        sys.exit(f"Verification failed: {exc}")
