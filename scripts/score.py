#!/usr/bin/env python3
"""Success rate per task and averaged over tasks, as in Table 1 of the paper.

    python3 scripts/score.py runs/eval/<policy>_trained.tsv runs/eval/<policy>_unseen.tsv

Each tsv is written by scripts/eval.sh (one row per prompt: task, successes, trials).
Episodes the policy server did not answer are excluded from the denominator.
"""
import argparse
import collections
import csv
import os
import sys

TASKS = ["SauceBottlesCrateTask", "MustardInRightBinTask", "LargerObjectRaisinBoxInBinTask", "BowlStackingLeftOnRightTask"]
SHORT = {"SauceBottlesCrateTask": "Sauce", "MustardInRightBinTask": "Mustard",
         "LargerObjectRaisinBoxInBinTask": "RaisinBox", "BowlStackingLeftOnRightTask": "BowlStacking"}


def rates(path):
    s, n = collections.Counter(), collections.Counter()
    with open(path) as f:
        for r in csv.DictReader(f, delimiter="\t"):
            s[r["task"]] += int(r["succ"])
            n[r["task"]] += int(r["total"])
    return {t: 100.0 * s[t] / n[t] for t in n if n[t]}, n


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("tsv", nargs="+")
    a = ap.parse_args()
    print(f"{'':<36}" + "".join(f"{SHORT[t]:>14}" for t in TASKS) + f"{'Average':>10}   (success %, higher is better)")
    for p in a.tsv:
        r, n = rates(p)
        cells = [f"{r[t]:>9.1f} ({n[t]:>3})" if t in r else f"{'–':>14}" for t in TASKS]
        avg = sum(r[t] for t in TASKS) / 4 if all(t in r for t in TASKS) else float("nan")
        name = os.path.basename(p)
        print(f"{name[:36]:<36}" + "".join(cells) + f"{avg:>10.1f}")


if __name__ == "__main__":
    sys.exit(main())
