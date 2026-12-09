"""Add the combined per-turn metric to heldout.json (run after every score_rl.py fetch).

turn_mean: per tray (first_strict + second_pass) / 2, averaged over the trays -- the share of the
two edits that were correct. Its components stay in the file and are reported next to it.
Interval: bootstrap over trays (95%); paired comparison: bootstrap of the per-tray difference and a
sign-flip permutation p-value.

    python kit_rl/results/derive.py
"""
import json
import random
from pathlib import Path

F = Path(__file__).resolve().parent / "heldout.json"
DRAWS = 20000


def score(t):
    return (bool(t["first_strict"]) + bool(t["second_pass"])) / 2


def boot(values, seed):
    rng = random.Random(seed)
    n = len(values)
    means = sorted(sum(values[rng.randrange(n)] for _ in range(n)) / n for _ in range(DRAWS))
    return [round(100 * means[int(0.025 * DRAWS)], 2), round(100 * means[int(0.975 * DRAWS) - 1], 2)]


def main():
    h = json.loads(F.read_text())
    per = h.get("per_tray", {})
    for arm, trays in per.items():
        v = [score(t) for t in trays.values()]
        h["summary"][arm]["turn_mean"] = {"mean": round(sum(v) / len(v), 4), "percent": round(100 * sum(v) / len(v), 2),
                                          "n": len(v), "ci95": boot(v, 0)}
    for spec, d in h.get("paired", {}).items():
        a, b = spec.split(":")
        if a not in per or b not in per:
            continue
        keys = sorted(set(per[a]) & set(per[b]))
        diff = [score(per[a][k]) - score(per[b][k]) for k in keys]
        obs = sum(diff) / len(diff)
        rng = random.Random(1)
        extreme = sum(abs(sum(x if rng.random() < 0.5 else -x for x in diff)) / len(diff) >= abs(obs) - 1e-12
                      for _ in range(DRAWS))
        d["turn_mean"] = {"delta_pp": round(100 * obs, 2), "ci95_pp": boot(diff, 2), "perm_p": round((extreme + 1) / (DRAWS + 1), 4)}
    F.write_text(json.dumps(h, indent=1))
    for arm, s in h["summary"].items():
        if "turn_mean" in s:
            print(f"{arm:28s} turn_mean {s['turn_mean']['percent']:5.1f}% {s['turn_mean']['ci95']}")
    for spec, d in h.get("paired", {}).items():
        if "turn_mean" in d:
            print(f"{spec:50s} {d['turn_mean']}")


if __name__ == "__main__":
    main()
