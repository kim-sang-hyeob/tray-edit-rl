"""Print training progress of every kit_rl run (selection uses the sparse = task reward).

    python kit_rl/progress.py [--json out.json]
"""
import argparse
import json
from pathlib import Path

RUNS = Path(__file__).resolve().parent / "runs"
KEYS = ("mean_sparse", "mean_shaped", "mean_first_strict", "mean_first_and_both", "mean_episode")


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
        table[d.name] = hist
        n = len(hist)
        half = max(1, n // 2)
        early, late = hist[:half], hist[half:] or hist[-1:]
        avg = lambda rows, k: sum(r[k] for r in rows) / len(rows)
        sec = sum(r["seconds"] for r in hist) / n
        print(f"{d.name:18s} rounds {n:2d} stepped {sum(r['stepped'] > 0 for r in hist):2d} "
              f"{sec:5.0f}s/round | sparse early {avg(early, 'mean_sparse'):.3f} late {avg(late, 'mean_sparse'):.3f} "
              f"| first_strict early {avg(early, 'mean_first_strict'):.3f} late {avg(late, 'mean_first_strict'):.3f} "
              f"| shaped late {avg(late, 'mean_shaped'):.3f}"
              f"{'  [complete]' if (d / 'complete.json').exists() else ''}")
    if args.json:
        Path(args.json).write_text(json.dumps(
            {k: [{kk: r.get(kk) for kk in ("step", "key", "stepped", "seconds", *KEYS)} for r in v]
             for k, v in table.items()}, indent=1))


if __name__ == "__main__":
    main()
