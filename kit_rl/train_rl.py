"""Reward-only RL for the two-turn tray-editing task (no demonstrations).

Starting point: the common single-edit warm-start LoRA of FLUX.2-klein-base-4B.
Each round takes one training tray (24 trays, fixed order per seed), samples G
two-turn episodes with the rollout ("old") adapter -- the second edit is
conditioned on the model's own first image -- scores them with the verifier and
updates the trainable ("default") LoRA with one of three RL update rules:

  nft   DiffusionNFT (forward-process RL): advantage-mixed positive / negative
        velocity targets around the old policy, small KL to the start adapter.
  awr   Advantage-weighted flow matching: flow-matching loss on the policy's own
        samples, weighted by softmax(A / tau) within the group.
  dpo   Online Diffusion-DPO: pairs (best, worst), (2nd best, 2nd worst), ...
        with different rewards; logistic loss on the difference of flow-matching
        errors of the policy relative to the frozen start adapter.

Rewards
  sparse  0.25 * strict first edit + 0.25 * strict first edit leaving a donor in
          both rows + 0.5 * both orders strictly correct  (the task's reward)
  shaped  sparse + 0.5 * dense, where dense gives partial credit:
          0.5 * count closeness max(0, 1 - |n_correct - k| / k) (zero if any
          illegal change or broken geometry) + 0.25 * count closeness * fraction
          of rows that still hold a donor + 0.25 * legal second edit relative to
          the model's own first image.
Model selection uses the sparse reward only, so partial credit cannot inflate it.

Credit (--credit)
  episode  one score per episode; its group advantage is applied to both the first
           and the second image (default; the original runs).
  turn     per-turn scores: the first image is scored on its own part of the reward
           (strict, both rows left, and for shaped the count / rows partial credit),
           the second image only on whether it is a legal second edit of the model's
           own first image. Each turn has its own group advantage, so a good second
           edit after a failed first edit still counts. Foresight is still rewarded
           in turn 1 through "both rows left". For dpo the pairs are formed per turn:
           turn 1 by its own score, turn 2 by whether the second edit is legal.

Fix runs (--init_from, --broken_penalty, --max_rounds): continue from another run's
adapter (also the KL / DPO reference), subtract a penalty when the first image fails
the shape / tray check, and stop after a fixed number of rounds.
"""
import argparse
import json
import random
import sys
import time
from pathlib import Path

HERE = Path(__file__).resolve().parent
KIT = HERE.parent
TWO = KIT / "twoturn"
sys.path[:0] = [str(TWO / "train"), str(TWO), str(KIT / "main/train"), str(KIT / "overnight/train")]

import numpy as np  # noqa: E402
import torch  # noqa: E402
from PIL import Image  # noqa: E402

import branches as base  # noqa: E402
import experiment as ex  # noqa: E402  (data, cache and start checkpoint helpers only)
import trajectory as tr  # noqa: E402  (FLUX sampler that captures clean endpoints)
from score_episode import score_first, score_second  # noqa: E402
from variants import setup_policy  # noqa: E402

RUNS = HERE / "runs"
ROWS_OF = ((0, 1, 2), (3, 4, 5))


def adapter_file(arm):
    """LoRA file of RUN or RUN@ROUND (a per-epoch milestone or the final adapter)."""
    name, _, rounds = arm.partition("@")
    d = RUNS / name
    if rounds:
        m = d / "checkpoints" / f"round{int(rounds):03d}"
        if (m / "complete.json").is_file():
            d = m
        elif json.loads((d / "complete.json").read_text())["rounds"] != int(rounds):
            raise ValueError(f"{arm}: no adapter saved at that round")
    f = d / "pytorch_lora_weights.safetensors"
    if not f.is_file():
        raise FileNotFoundError(f)
    return f


# ----------------------------------------------------------------------------- reward
def episode_reward(row, s1, s2):
    strict1, both, ep = bool(s1["pass"]), bool(s1["first_and_both"]), bool(s2["episode_pass"])
    sparse = 0.25 * strict1 + 0.25 * both + 0.5 * ep
    labels = s1.get("out_colors") or [None] * len(row["colors"])
    a, b, k, c = row["donor"], row["receiver"], row["k"], row["colors"]
    geometry = bool(s1.get("geometry_ok")) and bool(s1.get("tray_ok", True))
    n_ok = sum(1 for ci, oi in zip(c, labels) if ci == a and oi == b)
    illegal = sum(1 for ci, oi in zip(c, labels) if oi != ci and not (ci == a and oi == b))
    count = max(0.0, 1.0 - abs(n_ok - k) / k) if geometry and illegal == 0 else 0.0
    rows_left = [any(c[i] == a and labels[i] == a for i in slots) for slots in ROWS_OF]
    keep = count * (0.5 * rows_left[0] + 0.5 * rows_left[1])
    second_legal = float(bool(s2.get("pass")))
    dense = 0.5 * count + 0.25 * keep + 0.25 * second_legal
    turn1_sparse = 0.25 * strict1 + 0.25 * both
    return {"sparse": sparse, "dense": dense, "shaped": sparse + 0.5 * dense,
            "turn1_sparse": turn1_sparse, "turn1_shaped": turn1_sparse + 0.5 * (0.5 * count + 0.25 * keep),
            "turn2": second_legal,
            "first_strict": strict1, "first_and_both": both, "episode": ep,
            "n_correct_changes": n_ok, "illegal_changes": illegal, "geometry_ok": geometry,
            "second_legal": bool(s2.get("pass"))}


# ----------------------------------------------------------------------------- rollouts
def collect(pipe, folder, row, original, texts, tag, group, chunk=4):
    """G two-turn episodes with the rollout adapter; turn 2 edits the saved turn-1 PNG."""
    out = folder / "rollout.pt"
    if out.exists():
        return torch.load(out, map_location="cpu", weights_only=True)
    folder.mkdir(parents=True, exist_ok=True)
    pipe.transformer.set_adapter("old")
    pipe.transformer.eval()
    keys = [(tag, row["key"], i, 1) for i in range(group)]
    firsts, ends1, srcs1, times = [], [], [], None
    for c in range(0, group, chunk):
        pics, end, src, ts = tr.sample(pipe, original, texts[0], keys[c:c + chunk])
        if times is not None and not torch.equal(times, ts):
            raise ValueError("Inconsistent flow time grid")
        times = ts
        firsts += pics
        ends1.append(end)
        srcs1.append(src)
    episodes, ends2, srcs2 = [], [], []
    for i, image in enumerate(firsts):
        p1 = folder / f"{i}_first.png"
        tr.save_picture(image, p1)
        with Image.open(p1) as f:
            ref = f.convert("RGB")
        s1 = score_first(row, original, ref)
        second, end, src, ts2 = tr.sample(pipe, ref, texts[1], [(tag, row["key"], i, 2)])
        if not torch.equal(times, ts2):
            raise ValueError("Inconsistent flow time grid")
        tr.save_picture(second[0], folder / f"{i}_second.png")
        s2 = score_second(row, original, ref, second[0], first_score=s1)
        episodes.append(episode_reward(row, s1, s2))
        ends2.append(end)
        srcs2.append(src)
    blob = {"clean": [torch.cat(ends1), torch.cat(ends2)], "source": [torch.cat(srcs1), torch.cat(srcs2)],
            "times": times, "episodes": episodes}
    base.save_tensor(out, blob)
    base.save_json(folder / "episodes.json", {"key": row["key"], "episodes": episodes})
    return blob


# ----------------------------------------------------------------------------- losses
def _noised(batch, turn, i, key):
    times = batch["times"]
    idx = base.seed_for(*key, "t") % len(times)
    t = times[idx:idx + 1].cuda()
    x = batch["clean"][turn][i:i + 1].cuda().float()
    src = batch["source"][turn][i:i + 1].cuda()
    noise = torch.randn(x.shape, device="cuda", dtype=torch.float32, generator=base.generator(*key, "noise"))
    return x, src, t, noise, (1 - t) * x + t * noise


def _forward(net, adapter, z, src, t, ctx, grad):
    net.set_adapter(adapter)
    if grad:
        return base.kernel(net, z, src, t, *ctx)
    with torch.no_grad():
        return base.kernel(net, z, src, t, *ctx)


def update_nft(net, batch, adv, items, ctxs, tag, row, scale):
    mixing = 0.5 + 0.5 * np.clip(adv / base.ADV_CLIP, -1, 1)
    losses = []
    for turn, i in items:
        key = ("kitrl-nft", tag, row["key"], i, turn)
        x, src, t, noise, z = _noised(batch, turn, i, key)
        old = _forward(net, "old", z, src, t, ctxs[turn], False)
        ref = _forward(net, "ref", z, src, t, ctxs[turn], False)
        cur = _forward(net, "default", z, src, t, ctxs[turn], True)
        delta = base.BETA * (cur - old)
        pos = base.mse_clean(z, t, old + delta, x)
        neg = base.mse_clean(z, t, old - delta, x)
        r = float(mixing[turn][i])
        loss = (base.ADV_CLIP / base.BETA) * (r * pos + (1 - r) * neg) + base.KL * (cur - ref).square().mean()
        (loss * scale).backward()
        losses.append(float(loss.detach()))
    return {"loss": float(np.mean(losses))}


def update_awr(net, batch, adv, items, ctxs, tag, row, scale, tau=1.0):
    w = np.exp(adv / tau)
    w = w / w.mean(axis=1, keepdims=True)
    losses = []
    for turn, i in items:
        key = ("kitrl-awr", tag, row["key"], i, turn)
        x, src, t, noise, z = _noised(batch, turn, i, key)
        cur = _forward(net, "default", z, src, t, ctxs[turn], True)
        fm = (cur - (noise - x)).square().mean()
        loss = float(w[turn][i]) * fm
        (loss * scale).backward()
        losses.append(float(fm.detach()))
    return {"loss": float(np.mean(losses)), "weights": w.tolist()}


def update_dpo(net, batch, pairs, ctxs, tag, row, scale, beta):
    """Exact gradient of softplus(beta * Delta) computed one sample at a time:
    dL/de_w = beta * sigmoid(beta * Delta), dL/de_l = -beta * sigmoid(beta * Delta)."""
    losses, margins = [], []
    for turn, (w, l) in pairs:
        key = ("kitrl-dpo", tag, row["key"], w, l, turn)        # shared t and noise for the pair
        terms = {}
        for name, i in (("w", w), ("l", l)):
            x, src, t, noise, z = _noised(batch, turn, i, key)
            target = noise - x
            ref = _forward(net, "ref", z, src, t, ctxs[turn], False)
            cur = _forward(net, "default", z, src, t, ctxs[turn], False)
            terms[name] = (x, src, t, noise, z, float((cur - target).square().mean() - (ref - target).square().mean()))
        delta = terms["w"][5] - terms["l"][5]
        coef = beta / (1.0 + np.exp(-beta * delta))            # beta * sigmoid(beta * delta)
        for name, sign in (("w", 1.0), ("l", -1.0)):
            x, src, t, noise, z, _ = terms[name]
            cur = _forward(net, "default", z, src, t, ctxs[turn], True)
            e = (cur - (noise - x)).square().mean()
            (sign * coef * e * scale).backward()
        losses.append(float(np.logaddexp(0.0, beta * delta)))
        margins.append(-delta)
    return {"loss": float(np.mean(losses)), "implicit_margin": float(np.mean(margins))}


# ----------------------------------------------------------------------------- training
def run(args):
    base.GROUP = args.group
    torch.set_num_threads(2)
    rows = ex.read(ex.MANIFEST)
    ex.validate(rows)
    ex.prepare(rows)
    if base.sha(ex.COMMON) != ex.COMMON_SHA:
        raise RuntimeError("Common start checkpoint changed")
    order = list(range(len(rows)))
    random.Random(base.seed_for("two-turn-order-v1", args.seed)).shuffle(order)
    plan = [(e, i) for e in range(args.epochs) for i in order]
    if args.max_rounds:
        plan = plan[:args.max_rounds]

    name = args.name or f"{args.method}_{args.reward}_s{args.seed}"
    folder = RUNS / name
    folder.mkdir(parents=True, exist_ok=True)
    config = {k: v for k, v in vars(args).items()}
    if config["credit"] == "episode":
        config.pop("credit")                 # keeps configs of the original runs unchanged
    for k, default in (("init_from", None), ("broken_penalty", 0.0), ("max_rounds", None)):
        if config[k] == default:
            config.pop(k)                    # likewise for the options added for the fix runs
    if args.init_from:
        config["init_sha"] = base.sha(adapter_file(args.init_from))
    config.update(name=name, start="warmstart common LoRA", start_sha=ex.COMMON_SHA, rounds=len(plan),
                  board_order=[rows[i]["key"] for i in order], solver_steps=base.SOLVER_STEPS,
                  nft_beta=base.BETA, nft_adv_clip=base.ADV_CLIP, nft_kl=base.KL)
    cfile = folder / "config.json"
    if cfile.exists():
        # an existing run may only be extended with more epochs; everything else must match
        old = json.loads(cfile.read_text())
        strip = lambda c: {k: v for k, v in c.items() if k not in ("epochs", "rounds")}
        if strip(old) != strip(config) or config["epochs"] < old["epochs"]:
            raise ValueError("Configuration changed for an existing run folder")
    if (folder / "complete.json").exists():
        done = json.loads((folder / "complete.json").read_text())
        if done["rounds"] >= len(plan):
            print("already complete", name)
            return
        # extending a finished run: keep its final adapter as a milestone, then continue
        keep = folder / "checkpoints" / f"round{done['rounds']:03d}"
        keep.mkdir(parents=True, exist_ok=True)
        if not (keep / "complete.json").exists():
            (folder / "pytorch_lora_weights.safetensors").replace(keep / "pytorch_lora_weights.safetensors")
            (folder / "complete.json").replace(keep / "complete.json")
        else:
            (folder / "complete.json").unlink()
    base.save_json(cfile, config)

    start = {k.removeprefix("transformer."): v for k, v in base.load_file(str(ex.COMMON)).items()}
    if args.init_from:
        # continue from another run's adapter: default / old / ref all start from it, so the KL (nft)
        # and the reference policy (dpo) are relative to that adapter, not to the warm start
        init = {k.removeprefix("transformer."): v for k, v in base.load_file(str(adapter_file(args.init_from))).items()}
        if set(init) != set(start) or any(init[k].shape != start[k].shape for k in start):
            raise ValueError("init_from adapter does not match the warm-start LoRA layout")
        start = init
    torch.manual_seed(args.seed)
    texts = ex.state(ex.CACHE / "text.pt")
    pipe, net, named, opt = setup_policy(True, texts, start)      # default / old / ref all = start
    for g in opt.param_groups:
        g["lr"] = args.lr
    params = [p for _, p in named]
    history, n_updates = [], 0
    savepoint = folder / "training_state.pt"
    if savepoint.exists():
        saved = torch.load(savepoint, map_location="cpu", weights_only=True)
        for adapter, sd in saved["weights"].items():
            base.restore(net, sd, adapter)
        opt.load_state_dict(saved["optimizer"])
        history, n_updates = saved["history"], saved["n_updates"]
    shape = torch.empty(1, 128, 32, 32)
    ids = torch.cat([base.Klein._prepare_latent_ids(shape), base.Klein._prepare_image_ids([shape])], 1).cuda()

    for e, i in plan[len(history):]:
        if (folder / "STOP").exists():
            print("STOP file found; finishing early", flush=True)
            break
        tic = time.perf_counter()
        row = rows[i]
        embeds = [texts[row[k]].cuda() for k in ("prompt1", "prompt2")]
        ctxs = [(embeds[j], base.Klein._prepare_text_ids(embeds[j]).cuda(), ids) for j in range(2)]
        tag = f"{name}-e{e}"
        batch = collect(pipe, folder / "rollouts" / f"e{e}" / row["key"], row, ex.source_image(row), embeds,
                        tag, args.group)
        eps = batch["episodes"]
        # broken first image (shape / tray check failed): an explicit penalty so that it scores below
        # an intact image with the wrong number of changes (both are 0 otherwise)
        pen = args.broken_penalty * np.array([0.0 if ep["geometry_ok"] else 1.0 for ep in eps])
        r = np.array([ep[args.reward] for ep in eps], dtype=float) - pen
        if args.credit == "turn":
            per_turn = np.array([[ep[f"turn1_{args.reward}"] for ep in eps], [ep["turn2"] for ep in eps]], dtype=float)
            per_turn[0] -= pen
        else:
            per_turn = np.stack([r, r])
        live = [t for t in range(2) if per_turn[t].std() > 0]      # turns whose group has a signal
        note = {"step": len(history) + 1, "epoch": e, "key": row["key"],
                **{f"mean_{k}": float(np.mean([ep[k] for ep in eps]))
                   for k in ("sparse", "dense", "shaped", "first_strict", "first_and_both", "episode", "turn2")},
                "rewards": r.tolist(), "stepped": 0}
        if args.credit == "turn":
            note["turn_rewards"] = per_turn.tolist()
        if live:
            adv = np.zeros_like(per_turn)
            for t in live:
                adv[t] = (per_turn[t] - per_turn[t].mean()) / (per_turn[t].std() + 1e-4)
            note["advantages"] = adv.tolist() if args.credit == "turn" else adv[0].tolist()
            rng = random.Random(base.seed_for("kitrl-minibatch", tag, row["key"]))
            if args.method == "dpo" and args.credit == "turn":
                # per-turn preference pairs: turn 1 ranked by its own score, turn 2 by whether the
                # second edit is legal on the model's own first image
                units = []
                for t in live:
                    rt = per_turn[t]
                    rank = np.argsort(-rt, kind="stable")
                    units += [(t, (int(rank[j]), int(rank[-1 - j]))) for j in range(args.group // 2)
                              if rt[rank[j]] > rt[rank[-1 - j]]]
            elif args.method == "dpo":
                rank = np.argsort(-r, kind="stable")
                units = [(t, (int(rank[j]), int(rank[-1 - j]))) for j in range(args.group // 2)
                         if r[rank[j]] > r[rank[-1 - j]] for t in range(2)]
            else:
                units = [(t, j) for t in live for j in range(args.group)]
            rng.shuffle(units)
            chunks = [units[j::args.updates_per_round] for j in range(args.updates_per_round)]
            stats = []
            for mb in chunks:
                if not mb:
                    continue
                net.train()
                opt.zero_grad(set_to_none=True)
                scale = 1.0 / len(mb)
                if args.method == "nft":
                    s = update_nft(net, batch, adv, mb, ctxs, tag, row, scale)
                elif args.method == "awr":
                    s = update_awr(net, batch, adv, mb, ctxs, tag, row, scale)
                else:
                    s = update_dpo(net, batch, mb, ctxs, tag, row, scale, args.dpo_beta)
                if any(p.grad is not None for k, p in net.named_parameters() if ".old." in k or ".ref." in k):
                    raise RuntimeError("Frozen adapter received gradients")
                s["grad_norm"] = float(torch.nn.utils.clip_grad_norm_(params, 1.0, error_if_nonfinite=True))
                opt.step()
                n_updates += 1
                s["old_decay"] = base.update_old(net, named, n_updates)
                stats.append(s)
            note["stepped"] = len(stats)
            for k in ("loss", "grad_norm", "implicit_margin"):
                if stats and k in stats[0]:
                    note[k] = float(np.mean([s[k] for s in stats]))
        note["seconds"] = round(time.perf_counter() - tic, 1)
        history.append(note)
        print(json.dumps({k: note[k] for k in ("step", "key", "mean_sparse", "mean_shaped", "stepped", "seconds")}),
              flush=True)
        weights = {a: base.state_dict(net, a) for a in ("default", "old")}
        base.save_tensor(savepoint, {"history": history, "n_updates": n_updates, "weights": weights,
                                     "optimizer": opt.state_dict()})
        base.save_json(folder / "history.json", history)
        if len(history) % len(rows) == 0 and len(history) < len(plan):   # milestone after every epoch
            save_adapter(folder / "checkpoints" / f"round{len(history):03d}", net, name, history, n_updates, args)

    if not all(torch.equal(v, start[k]) for k, v in base.state_dict(net, "ref").items()):
        raise RuntimeError("Frozen start adapter changed")
    save_adapter(folder, net, name, history, n_updates, args)
    print("complete", name, flush=True)


def save_adapter(folder, net, name, history, n_updates, args):
    folder.mkdir(parents=True, exist_ok=True)
    net.set_adapter("default")
    weights = base.state_dict(net, "default")
    tmp = "next.safetensors"
    base.Klein.save_lora_weights(str(folder), transformer_lora_layers=weights, weight_name=tmp, safe_serialization=True)
    dest = folder / "pytorch_lora_weights.safetensors"
    (folder / tmp).replace(dest)
    base.save_json(folder / "complete.json", {
        "name": name, "sha256": base.sha(dest), "rounds": len(history), "updates": n_updates,
        "online_episodes": args.group * len(history), "stepped_rounds": sum(h["stepped"] > 0 for h in history),
        "active_seconds": round(sum(h["seconds"] for h in history), 1), "start_sha": ex.COMMON_SHA})


if __name__ == "__main__":
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("method", choices=["nft", "awr", "dpo"])
    ap.add_argument("--reward", choices=["sparse", "shaped"], default="shaped")
    ap.add_argument("--seed", type=int, default=31)
    ap.add_argument("--group", type=int, default=8)
    ap.add_argument("--epochs", type=int, default=1)
    ap.add_argument("--lr", type=float, default=2e-4)
    ap.add_argument("--updates_per_round", type=int, default=2)
    ap.add_argument("--dpo_beta", type=float, default=1000.0)
    ap.add_argument("--credit", choices=["episode", "turn"], default="episode",
                    help="episode: one advantage for both turns; turn: separate per-turn scores")
    ap.add_argument("--init_from", default=None,
                    help="continue from another run's adapter, RUN or RUN@ROUND (also the KL / DPO reference)")
    ap.add_argument("--max_rounds", type=int, default=None, help="stop after this many rounds")
    ap.add_argument("--broken_penalty", type=float, default=0.0,
                    help="subtract this from the reward of an episode whose first image fails the shape / tray check")
    ap.add_argument("--name", default=None)
    run(ap.parse_args())
