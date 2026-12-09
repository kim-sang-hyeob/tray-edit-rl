"""Print training progress of every kit_rl run (selection uses the sparse = task reward).

    python kit_rl/progress.py [--json out.json]
"""
import argparse
import json
from pathlib import Path

RUNS = Path(__file__).resolve().parent / "runs"
KEYS = ("mean_sparse", "mean_shaped", "mean_first_strict", "mean_first_and_both", "mean_episode", "mean_turn2")


def round_episodes(run, r):
    f = run / "rollouts" / f"e{r.get('epoch', 0)}" / r["key"] / "episodes.json"
    return json.loads(f.read_text())["episodes"] if f.exists() else None


def turn2(run, r):
    """Share of the round's episodes whose second edit is legal on the model's own first image.
    Runs started before --credit existed did not log it; read it from the saved rollout scores."""
    if r.get("mean_turn2") is not None:
        return r["mean_turn2"]
    eps = round_episodes(run, r)
    return None if eps is None else sum(bool(e.get("second_legal")) for e in eps) / len(eps)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--json", default=None)
    args = ap.parse_args()
    table = {}
    for d in sorted(RUNS.iterdir()):
        h = d / "history.json"
        if not h.exists():
            continue
        hist = json.loads(h.read_text())
        for r in hist:
            r["mean_turn2"] = turn2(d, r)
            eps = round_episodes(d, r) or []
            fail = [e for e in eps if not e.get("first_strict")]
            r["n_first_fail"] = len(fail)                                   # first edit wrong ...
            r["n_second_ok_after_fail"] = sum(bool(e.get("second_legal")) for e in fail)  # ... second still legal
        table[d.name] = hist
        n = len(hist)
        half = max(1, n // 2)
        early, late = hist[:half], hist[half:] or hist[-1:]
        avg = lambda rows, k: sum(r[k] for r in rows) / len(rows)
        sec = sum(r["seconds"] for r in hist) / n
        print(f"{d.name:18s} rounds {n:2d} stepped {sum(r['stepped'] > 0 for r in hist):2d} "
              f"{sec:5.0f}s/round | sparse early {avg(early, 'mean_sparse'):.3f} late {avg(late, 'mean_sparse'):.3f} "
              f"| first_strict early {avg(early, 'mean_first_strict'):.3f} late {avg(late, 'mean_first_strict'):.3f} "
              f"| shaped late {avg(late, 'mean_shaped'):.3f} | second ok late {avg([r for r in late if r['mean_turn2'] is not None] or [{'mean_turn2': 0}], 'mean_turn2'):.3f}"
              f"{'  [complete]' if (d / 'complete.json').exists() else ''}")
    if args.json:
        Path(args.json).write_text(json.dumps(
            {k: [{kk: r.get(kk) for kk in ("step", "key", "stepped", "seconds", *KEYS, "n_first_fail", "n_second_ok_after_fail")} for r in v]
             for k, v in table.items()}, indent=1))


if __name__ == "__main__":
    main()
