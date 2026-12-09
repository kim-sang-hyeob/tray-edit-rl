"""Score held-out two-turn outputs with the episode verifier and summarise with 95% CIs.

    python kit_rl/score_rl.py --arms start nft_shaped_s31 ... [--old sft_31 hybrid_31 ...]
          [--paired nft_shaped_s31:start ...] --out kit_rl/results/heldout.json

--arms   kit_rl evaluation outputs (twoturn/evaluation/outputs_kitrl/<arm>)
--old    earlier twoturn arms (twoturn/evaluation/outputs/<arm>), rescored the same way
Metrics per arm over the 96 held-out trays:
  first_strict    first edit exactly correct
  first_and_both  ... and a donor token left in both rows (the foresight the task needs)
  episode         both orders strictly correct
  second_pass     the second edit is a legal second edit of the model's own first image
                  (judged on whatever the first edit produced)
  episode_given_setup  episodes solved among trays whose first edit was strict and left a
                  donor in both rows (how often a good set-up is converted in turn 2)
Intervals: Wilson 95% for rates; for paired differences between two arms on the
same trays, exact two-sided McNemar p and a 95% percentile bootstrap (20,000 draws).
"""
import argparse
import json
import math
import random
import sys
from pathlib import Path

from PIL import Image

HERE = Path(__file__).resolve().parent
KIT = HERE.parent
TWO = KIT / "twoturn"
sys.path[:0] = [str(TWO), str(KIT)]
from score_episode import score_episode  # noqa: E402

MANIFEST = TWO / "data/test/manifest.json"
METRICS = ("first_strict", "first_and_both", "episode", "second_pass")


def wilson(k, n, z=1.959964):
    if n == 0:
        return [0.0, 0.0]
    p = k / n
    d = 1 + z * z / n
    c = (p + z * z / (2 * n)) / d
    h = z * math.sqrt(p * (1 - p) / n + z * z / (4 * n * n)) / d
    return [round(100 * (c - h), 2), round(100 * (c + h), 2)]


def mcnemar(b, c):
    n = b + c
    if n == 0:
        return 1.0
    tail = sum(math.comb(n, i) for i in range(0, min(b, c) + 1)) / 2 ** n
    return min(1.0, 2 * tail)


def score_arm(folder, rows):
    out = {}
    for row in rows:
        d = folder / row["key"]
        with Image.open(TWO / "data/test" / row["path"]) as f:
            original = f.convert("RGB")
        with Image.open(d / "turn1.png") as f1, Image.open(d / "turn2.png") as f2:
            res = score_episode(row, original, f1.convert("RGB"), f2.convert("RGB"))
        if "second" not in res:
            raise KeyError(f"score_episode result has no 'second' entry: {sorted(res)}")
        out[row["key"]] = {"first_strict": bool(res["first"]["pass"]),
                           "second_pass": bool(res["second"]["pass"]),
                           "second_failures": res["second"].get("failures", []),
                           "first_and_both": bool(res["first"]["first_and_both"]),
                           "episode": bool(res["episode_pass"]),
                           "first_failures": res["first"].get("failures", []),
                           "changed": res["first"].get("changed")}
    return out


def summarise(per_tray):
    n = len(per_tray)
    s = {}
    for m in METRICS:
        k = sum(v[m] for v in per_tray.values())
        s[m] = {"k": k, "n": n, "percent": round(100 * k / n, 2), "wilson95": wilson(k, n)}
    setup = [v for v in per_tray.values() if v["first_and_both"]]
    k = sum(v["episode"] for v in setup)
    s["episode_given_setup"] = {"k": k, "n": len(setup), "percent": round(100 * k / len(setup), 2) if setup else None,
                                "wilson95": wilson(k, len(setup))}
    return s


def paired(a, b, metric, draws=20000, seed=0):
    keys = sorted(a)
    x = [int(a[k][metric]) for k in keys]
    y = [int(b[k][metric]) for k in keys]
    fixed = sum(1 for i, j in zip(x, y) if i and not j)
    lost = sum(1 for i, j in zip(x, y) if j and not i)
    rng = random.Random(seed)
    n = len(keys)
    diffs = []
    for _ in range(draws):
        idx = [rng.randrange(n) for _ in range(n)]
        diffs.append(100 * sum(x[i] - y[i] for i in idx) / n)
    diffs.sort()
    return {"delta_pp": round(100 * (sum(x) - sum(y)) / n, 2),
            "ci95_pp": [round(diffs[int(0.025 * draws)], 2), round(diffs[int(0.975 * draws) - 1], 2)],
            "a_only": fixed, "b_only": lost, "mcnemar_p": mcnemar(fixed, lost)}


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--arms", nargs="*", default=[])
    ap.add_argument("--old", nargs="*", default=[])
    ap.add_argument("--paired", nargs="*", default=[], help="A:B pairs")
    ap.add_argument("--out", default=str(HERE / "results/heldout.json"))
    args = ap.parse_args()
    rows = json.loads(MANIFEST.read_text())
    per = {}
    for arm in args.arms:
        per[arm] = score_arm(TWO / "evaluation/outputs_kitrl" / arm, rows)
    for arm in args.old:
        per[arm] = score_arm(TWO / "evaluation/outputs" / arm, rows)
    result = {"n_trays": len(rows), "summary": {a: summarise(v) for a, v in per.items()}, "paired": {}}
    for spec in args.paired:
        a, b = spec.split(":")
        result["paired"][spec] = {m: paired(per[a], per[b], m) for m in METRICS}
    result["per_tray"] = per
    out = Path(args.out)
    out.parent.mkdir(parents=True, exist_ok=True)
    out.write_text(json.dumps(result, indent=1))
    for a, s in result["summary"].items():
        print(a, " | ".join(f"{m} {s[m]['k']}/{s[m]['n']} {s[m]['wilson95']}" for m in METRICS))
    for spec, d in result["paired"].items():
        print(spec, " | ".join(f"{m} {v['delta_pp']:+.1f}pp {v['ci95_pp']} p={v['mcnemar_p']:.3g}" for m, v in d.items()))


if __name__ == "__main__":
    main()
