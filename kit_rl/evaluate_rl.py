"""Generate held-out two-turn edits for kit_rl adapters with the frozen twoturn protocol.

    python kit_rl/evaluate_rl.py <arm> <shard 0-7>

<arm> is "start" (the common warm-start LoRA, i.e. the model before any RL), a kit_rl
run name (its final adapter), or "<run>@<rounds>" for the adapter saved after that many
rounds (kit_rl/runs/<run>/checkpoints/round<NNN>/, or the final adapter if it has exactly
that many rounds). Protocol and checks come unchanged from twoturn/evaluation/evaluate.py:
96 held-out trays, 512x512, 20 steps, CFG 4, one image per turn, the turn-1 PNG is the
turn-2 input, fixed per-tray noise seeds.
Outputs go to twoturn/evaluation/outputs_kitrl/<arm>/<tray>/turn{1,2}.png.
"""
import json
import sys
from pathlib import Path

HERE = Path(__file__).resolve().parent
KIT = HERE.parent
sys.path.insert(0, str(KIT / "twoturn/evaluation"))
import evaluate as E  # noqa: E402

RUNS = HERE / "runs"
E.OUTPUT = E.ROOT / "evaluation" / "outputs_kitrl"   # must stay inside twoturn/ (paths are stored relative to it)


def folder(arm):
    if arm == "start":
        return KIT / "warmstart/run"
    if "@" in arm:
        name, rounds = arm.split("@")
        d = RUNS / name / "checkpoints" / f"round{int(rounds):03d}"
        final = RUNS / name / "complete.json"
        if not (d / "complete.json").is_file() and final.is_file() and json.loads(final.read_text())["rounds"] == int(rounds):
            d = RUNS / name
        return d
    return RUNS / arm


def checkpoint(arm):
    d = folder(arm)
    return d / "pytorch_lora_weights.safetensors", d / "complete.json"


E.checkpoint = checkpoint

if __name__ == "__main__":
    arm, shard = sys.argv[1], int(sys.argv[2])
    if not checkpoint(arm)[1].is_file():
        raise SystemExit(f"no finished checkpoint for {arm}")
    E.run(arm, shard)
