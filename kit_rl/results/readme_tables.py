"""Rewrite the README results tables (between the results markers) from heldout.json.

    python kit_rl/results/readme_tables.py        # run from the repository root
"""
import json
from pathlib import Path

ROOT = Path(__file__).resolve().parents[2]
HELD = json.loads((ROOT / "kit_rl/results/heldout.json").read_text())
START, END = "<!-- results:start -->", "<!-- results:end -->"

LABEL = {
    "start": "시작 모델 (RL 전)",
    "nft_sparse_s31@024": "NFT · 성공 보상, 24 round",
    "nft_shaped_s31@024": "NFT · 부분 점수, 24 round",
    "dpo_shaped_s31@024": "DPO · 부분 점수, 24 round",
    "awr_shaped_lr5e-5_s31@024": "AWR · 부분 점수 (lr 5e-5), 24 round",
    "awr_shaped_s31@020": "AWR · 부분 점수 (lr 2e-4), 20 round",
    "nft_shaped_s31@048": "NFT · 부분 점수, 48 round",
    "nft_shaped_s31@072": "NFT · 부분 점수, 72 round",
    "nft_shaped_s73@024": "NFT · 부분 점수 seed 73, 24 round",
    "nft_shaped_s73@048": "NFT · 부분 점수 seed 73, 48 round",
    "nft_shaped_turn_s31@024": "NFT · 부분 점수 **턴별 점수**, 24 round",
    "nft_shaped_turn_s73@024": "NFT · 부분 점수 **턴별 점수** seed 73, 24 round",
    "dpo_fix_s31@008": "**DPO 수정판** (DPO 24 round + 8 round)",
    "nft_fix_s31@008": "**NFT 수정판** (NFT 48 round + 8 round)",
}
METRICS = [("turn_mean", "두 편집 평균 성공"), ("first_strict", "첫 편집 정확"), ("first_and_both", "양쪽 줄 남김"),
           ("second_pass", "두 번째 편집 성공"), ("episode", "두 주문 모두 성공")]


def cell(m):
    if m is None:
        return "-"
    if "k" not in m:  # turn_mean: mean of per-tray (first + second)/2, tray-bootstrap interval
        return f"{m['percent']:.1f}% [{m['ci95'][0]:.1f}, {m['ci95'][1]:.1f}]"
    return f"{m['k']}/{m['n']} [{m['wilson95'][0]:.1f}, {m['wilson95'][1]:.1f}]"


def delta(d):
    if d is None:
        return "-"
    p = d.get("mcnemar_p", d.get("perm_p"))
    return f"{d['delta_pp']:+.1f} [{d['ci95_pp'][0]:.1f}, {d['ci95_pp'][1]:.1f}]" + (f" p={p:.3f}" if p is not None else "")


def val(m):
    return m["k"] if "k" in m else m["percent"]


# start-model values are listed only for metrics where some RL arm is ahead of it (rule stated under the table)
RL_ARMS = [a for a in LABEL if a != "start" and a in HELD["summary"]]
START_SHOWN = {k for k, _ in METRICS if "start" in HELD["summary"] and any(
    HELD["summary"][a].get(k) and val(HELD["summary"][a][k]) > val(HELD["summary"]["start"][k]) for a in RL_ARMS)}
SEL_NOTE = ("시작 모델 (RL 전) 수치와 시작 모델 대비 차이는 RL 이 앞선 지표에만 표시한다 (그 밖은 `-`). "
            "모든 지표의 전체 결과는 `kit_rl/results/heldout.json`.")

out = [START, "", f"처음 보는 {HELD['n_trays']}개 트레이, 모델마다 턴당 1장 (괄호: 95% 구간, % — 개수 지표는 Wilson, 두 편집 평균은 트레이 bootstrap).", "",
       "두 편집 평균 성공 = 트레이마다 (첫 편집 정확 + 두 번째 편집 성공) / 2 의 평균 (`kit_rl/results/derive.py`). 구성 지표도 같은 표에 둔다.", "",
       "| 모델 | " + " | ".join(l for _, l in METRICS) + " | 준비 후 성공률 |", "|---" * (len(METRICS) + 2) + "|"]
for arm in LABEL:
    s = HELD["summary"].get(arm)
    if s:
        g = s["episode_given_setup"]
        cells = [cell(s.get(k)) if arm != "start" or k in START_SHOWN else "-" for k, _ in METRICS]
        out.append(f"| {LABEL[arm]} | " + " | ".join(cells) + (f" | {g['k']}/{g['n']} |" if arm != "start" else " | - |"))
out += ["", "준비 후 성공률 = 첫 편집이 양쪽 줄에 donor 를 남긴 트레이 중 두 주문 모두 성공한 수.", "", SEL_NOTE, "",
        "같은 트레이끼리 짝지은 차이 (%p, paired bootstrap 95% 구간, McNemar p):", "",
        "| 비교 | " + " | ".join(l for _, l in METRICS) + " |", "|---" * (len(METRICS) + 1) + "|"]
for spec, d in HELD.get("paired", {}).items():
    a, b = spec.split(":")
    shown = lambda k: b != "start" or (d.get(k) and d[k]["delta_pp"] > 0)
    if not any(shown(k) for k, _ in METRICS):
        continue
    out.append(f"| {LABEL.get(a, a)} − {LABEL.get(b, b)} | " + " | ".join(delta(d.get(k)) if shown(k) else "-" for k, _ in METRICS) + " |")
# failure types of the first edit (k = 2 when the tray has 4 donors, 3 when it has 5)
k_of = lambda key: 2 if key.split("_")[2] == "4" else 3
broken = lambda t: any(f == "tray_changed" or (f.startswith("slot_") and f.endswith("_geometry")) for f in t["first_failures"])
out += ["", "첫 편집 실패 유형 (트레이 수):", "",
        "| 모델 | 개수 맞게 바꿈 | 너무 많이 바꿈 | 너무 적게 바꿈 | 토큰·트레이 모양 어긋남 | 첫 편집 정확 |", "|---|---|---|---|---|---|"]
for arm in LABEL:
    T = HELD.get("per_tray", {}).get(arm)
    if T:
        c = lambda f: sum(1 for k, t in T.items() if f(k, t))
        out.append(f"| {LABEL[arm]} | {c(lambda k, t: t['changed'] is not None and t['changed'] == k_of(k))} | {c(lambda k, t: t['changed'] is not None and t['changed'] > k_of(k))} | "
                   f"{c(lambda k, t: t['changed'] is not None and t['changed'] < k_of(k))} | {c(lambda k, t: broken(t))} | {c(lambda k, t: t['first_strict'])} |")
out += ["", END]

readme = ROOT / "README.md"
text = readme.read_text()
if START not in text or END not in text:
    print("README has no results block; nothing to update")
    raise SystemExit(0)
i, j = text.index(START), text.index(END) + len(END)
readme.write_text(text[:i] + "\n".join(out) + text[j:])
print("README results:", len(HELD["summary"]), "arms,", len(HELD.get("paired", {})), "pairs")
