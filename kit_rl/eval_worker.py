"""Held-out evaluation worker for one GPU, fed by a shared file queue.

    CUDA_VISIBLE_DEVICES=2 kit_rl/eval_worker.sh            # run until the queue is empty
    python kit_rl/eval_worker.py --enqueue 10 start 20 nft_shaped_s31@024 ...

Jobs are kit_rl/queue/todo/<priority>_<arm>_<shard>.job. A worker claims the first job (in
priority order) whose checkpoint already exists by renaming it into doing/, so several GPUs
can share one queue; jobs for checkpoints that do not exist yet wait. Finished jobs move to
done/, failed ones to failed/ (with the traceback in the worker log).
"""
import argparse
import os
import sys
import time
import subprocess
from pathlib import Path

HERE = Path(__file__).resolve().parent
Q = HERE / "queue"


def enqueue(pairs):
    (Q / "todo").mkdir(parents=True, exist_ok=True)
    for prio, arm in zip(pairs[::2], pairs[1::2]):
        for shard in range(8):
            name = f"{int(prio):03d}_{arm}_{shard}.job"
            if not any((Q / s / name).exists() for s in ("todo", "doing", "done")):
                (Q / "todo" / name).write_text(f"{arm} {shard}\n")
    print(len(list((Q / "todo").glob("*.job"))), "jobs waiting")


def work():
    # Each job runs evaluate_rl.py in a fresh process: loading the pipeline a second time inside
    # one process fails on this server ("CUDA driver error: invalid argument" or a
    # CUDACachingAllocator assert), so the worker itself never touches CUDA.
    sys.path.insert(0, str(HERE))
    import evaluate_rl as R
    gpu = os.environ.get("CUDA_VISIBLE_DEVICES", "?")
    for sub in ("doing", "done", "failed"):
        (Q / sub).mkdir(parents=True, exist_ok=True)
    while True:
        jobs = sorted((Q / "todo").glob("*.job"))
        if not jobs:
            print("queue empty", flush=True)
            return
        claimed = None
        for job in jobs:
            try:
                arm, shard = job.read_text().split()
            except FileNotFoundError:
                continue
            if not R.checkpoint(arm)[1].is_file():
                continue
            mine = Q / "doing" / f"{job.stem}.gpu{gpu}.job"
            try:
                job.rename(mine)
            except FileNotFoundError:
                continue
            claimed = (mine, arm, int(shard))
            break
        if claimed is None:
            time.sleep(60)
            continue
        mine, arm, shard = claimed
        tic = time.time()
        print(f"start {arm} shard {shard} on gpu {gpu}", flush=True)
        for attempt in (1, 2):
            code = subprocess.run([sys.executable, "-u", str(HERE / "evaluate_rl.py"), arm, str(shard)]).returncode
            if code == 0:
                break
            print(f"attempt {attempt} for {arm} shard {shard} exited with {code}", flush=True)
        if code == 0:
            mine.rename(Q / "done" / mine.name)
            print(f"done {arm} shard {shard} in {time.time() - tic:.0f}s", flush=True)
        else:
            mine.rename(Q / "failed" / mine.name)


if __name__ == "__main__":
    ap = argparse.ArgumentParser()
    ap.add_argument("--enqueue", nargs="*", help="priority arm [priority arm ...]")
    a = ap.parse_args()
    enqueue(a.enqueue) if a.enqueue else work()
