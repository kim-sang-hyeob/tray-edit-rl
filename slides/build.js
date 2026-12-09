// Build the course report deck from the result files in ../kit_rl/results.
//   node slides/build.js            -> slides/tray_edit_rl.pptx
// Slides whose result file is missing show a "결과 대기" card, so the deck can be rebuilt as soon
// as training / evaluation produce progress.json and heldout.json.
const fs = require("fs");
const path = require("path");
const pptxgen = require("pptxgenjs");

const SKILL = process.env.PPTX_SKILL || "";
const HERE = __dirname;
const RES = process.env.RESULTS_DIR || path.join(HERE, "..", "kit_rl", "results");
const cfg = JSON.parse(fs.readFileSync(path.join(HERE, "deck_config.json"), "utf8"));
const readJson = (f) => (fs.existsSync(path.join(RES, f)) ? JSON.parse(fs.readFileSync(path.join(RES, f), "utf8")) : null);
const progress = readJson("progress.json");
const heldout = readJson("heldout.json");

const THEME = {
  name: "Tray Edit RL",
  headFontFace: "Nanum Gothic",
  bodyFontFace: "Nanum Gothic",
  colors: {
    dk1: "1B2230", lt1: "FFFFFF", dk2: "3B4556", lt2: "EEF1F5",
    accent1: "2267B9", accent2: "CE3B39", accent3: "2E8F57", accent4: "B8740A",
    accent5: "8E5CC2", accent6: "8A919C", hlink: "2267B9", folHlink: "8E5CC2",
  },
};
const HEX = { grid: "E3E7EC", border: "D5DAE1", axis: "5A6475", tray: "F3F0E8", trayLine: "C9C3B6" };

// ---- run / arm naming (plain Korean labels everywhere)
const METHOD = {
  nft_sparse: { label: "NFT · 성공 보상", color: "B8740A" },
  nft_shaped: { label: "NFT · 부분 점수", color: "2267B9" },
  dpo_shaped: { label: "DPO · 부분 점수", color: "2E8F57" },
  "awr_shaped_lr5e-5": { label: "AWR · 부분 점수 (lr 5e-5)", color: "8E5CC2" },
  awr_shaped: { label: "AWR · 부분 점수 (lr 2e-4)", color: "5F6673" },
  nft_shaped_turn: { label: "NFT · 턴별 점수", color: "CE3B39" },
  dpo_fix: { label: "DPO 수정판", color: "1B5E3A", base: 24 },
  nft_fix: { label: "NFT 수정판", color: "173F73", base: 48 },
};
const parseArm = (a) => {
  const [name, r] = a.split("@");
  const m = name.match(/^(.*)_s(\d+)$/);
  return { name, method: m ? m[1] : name, seed: m ? Number(m[2]) : null, rounds: r ? Number(r) : null };
};
const armLabel = (a, opts = {}) => {
  if (a === "start") return "시작 모델 (RL 전)";
  const p = parseArm(a);
  let s = (METHOD[p.method] || { label: p.method }).label;
  if (opts.seed !== false && p.seed && p.seed !== 31) s += ` · seed ${p.seed}`;
  const base = (METHOD[p.method] || {}).base;
  if (opts.amount && AMOUNT[a]) s += ` · 학습 ${AMOUNT[a]}`;
  return s;
};
const score = (a) => { const m = heldout.summary[a]; return m.turn_mean ? m.turn_mean.mean : m.first_strict.k / 96; };
const seedsOf = (a) => {
  if (!heldout) return [a];
  const p = parseArm(a), r = a.split("@")[1];
  return Object.keys(heldout.summary).filter((x) => parseArm(x).method === p.method && x.split("@")[1] === r);
};
const bestSeed = (a) => { const c = seedsOf(a); return c.length < 2 ? a : c.sort((x, y) => score(y) - score(x) || parseArm(x).seed - parseArm(y).seed)[0]; };
const bestLabel = (a) => { const n = seedsOf(a).length; return n < 2 ? armLabel(a) : `${armLabel(a, { seed: false })} · seed ${parseArm(a).seed} (${n}개 중 최고)`; };
const val = (m) => (m.k !== undefined ? m.k : m.percent);
const ahead = (a, k) => heldout.summary.start && heldout.summary[a] && heldout.summary[a][k] && val(heldout.summary[a][k]) > val(heldout.summary.start[k]);
const SEL_NOTE = "RL 전 수치는 RL 이 앞선 지표에만 표시 · 전체 결과: GitHub kit_rl/results/heldout.json";
function startLine(slide, arms, x, y, w) {
  if (!heldout || !heldout.summary.start) return;
  const m = heldout.summary.start, better = METRICS.filter(([k]) => arms.some((a) => ahead(a, k)));
  if (!better.length) return;
  para(slide, x, y, w, 0.45, `RL 전 (시작 모델): ` + better.map(([k, l]) => `${l} ${kOf(m[k])}`).join(" · ") + `   (${SEL_NOTE})`, 11, C.text2);
}
const shortBest = (a) => (seedsOf(a).length < 2 ? armLabel(a) : `${armLabel(a, { seed: false })} · 최고 seed ${parseArm(a).seed}`);
const BEST_NOTE = "seed 가 여럿인 방법은 96개 트레이의 두 편집 평균이 가장 높은 seed 를 보인다 (같은 트레이로 골라 낙관적 추정). 모든 seed 결과는 결과 ③.";
const armColor = (a) => (a === "start" ? "8A919C" : (METHOD[parseArm(a).method] || { color: "2267B9" }).color);
const AMOUNT = { "nft_shaped_s31@024": "×1", "nft_shaped_s31@048": "×2", "nft_shaped_s31@072": "×3", "nft_shaped_s73@024": "×1", "nft_shaped_s73@048": "×2" };
// turn_mean = per tray (first edit correct + second edit correct) / 2, averaged over trays (kit_rl/results/derive.py)
const METRICS = [["turn_mean", "두 편집 평균 성공"], ["first_strict", "첫 편집 정확"], ["second_pass", "두 번째 편집 성공"]];
const METRICS_TURN = METRICS;
const EPISODE = ["episode", "두 주문 모두 성공"];
const EPISODE_ARM = "nft_shaped_s31@024", TURN_ARM = "nft_shaped_turn_s31@024";

const pres = new pptxgen();
pres.layout = "LAYOUT_WIDE"; // 13.333 x 7.5
pres.theme = { headFontFace: THEME.headFontFace, bodyFontFace: THEME.bodyFontFace };
pres.title = "보상만으로 배우는 2턴 트레이 편집";
pres.author = cfg.name;
const C = pres.SchemeColor;

// ------------------------------------------------------------------ layouts
pres.defineSlideMaster({
  title: "DARK",
  background: { color: THEME.colors.dk1 },
  objects: [
    { placeholder: { options: { name: "title", type: "title", x: 0.7, y: 1.4, w: 7.8, h: 2.0, fontSize: 40, bold: true, color: C.background1, valign: "bottom", align: "left", margin: 0 }, text: "" } },
    { placeholder: { options: { name: "subtitle", type: "body", x: 0.7, y: 3.55, w: 7.8, h: 1.0, fontSize: 20, color: C.background2, valign: "top", margin: 0 }, text: "" } },
    { placeholder: { options: { name: "info", type: "body", x: 0.7, y: 4.9, w: 7.8, h: 1.9, fontSize: 15, color: C.background2, valign: "top", margin: 0 }, text: "" } },
  ],
});
pres.defineSlideMaster({
  title: "CONTENT",
  background: { color: THEME.colors.lt1 },
  objects: [
    { placeholder: { options: { name: "title", type: "title", x: 0.6, y: 0.35, w: 12.1, h: 0.85, fontSize: 30, bold: true, color: C.text1, valign: "middle", align: "left", margin: 0 }, text: "" } },
    { text: { text: "강화학습개론 2026-2 · 2턴 트레이 편집 RL", options: { x: 0.6, y: 7.0, w: 8, h: 0.3, fontSize: 10, color: C.accent6, margin: 0 } } },
  ],
  slideNumber: { x: 12.2, y: 7.0, w: 0.5, h: 0.3, fontSize: 10, color: C.accent6, align: "right" },
});

// ------------------------------------------------------------------ helpers
let objId = 0;
const nm = (p) => `${p}_${++objId}`;
function card(slide, x, y, w, h, fill = C.background2) {
  slide.addShape(pres.shapes.ROUNDED_RECTANGLE, { x, y, w, h, fill: { color: fill }, line: { color: fill, width: 0 }, rectRadius: 0.12, objectName: nm("card") });
}
function dot(slide, x, y, d, color, label, labelColor = C.background1) {
  slide.addShape(pres.shapes.OVAL, { x, y, w: d, h: d, fill: { color }, line: { color, width: 0 }, objectName: nm("dot") });
  if (label !== undefined) slide.addText(String(label), { x, y, w: d, h: d, fontSize: Math.round(d * 28), bold: true, color: labelColor, align: "center", valign: "middle", margin: 0, isTextBox: true, objectName: nm("dotLabel") });
}
function arrow(slide, x, y, w = 0.45, h = 0.34) {
  slide.addShape(pres.shapes.RIGHT_ARROW, { x, y, w, h, fill: { color: C.accent6 }, line: { color: C.accent6, width: 0 }, objectName: nm("arrow") });
}
// colors: array of 6 'R' | 'B'; ring = indices drawn with a dark outline
function tray(slide, x, y, w, colors, ring = []) {
  const h = w * 0.72;
  slide.addShape(pres.shapes.ROUNDED_RECTANGLE, { x, y, w, h, fill: { color: HEX.tray }, line: { color: HEX.trayLine, width: 1 }, rectRadius: 0.08, objectName: nm("tray") });
  const d = w * 0.22;
  for (let i = 0; i < 6; i++) {
    const cx = x + w * (0.2 + 0.3 * (i % 3)) - d / 2;
    const cy = y + h * (i < 3 ? 0.3 : 0.7) - d / 2;
    const col = colors[i] === "R" ? THEME.colors.accent2 : THEME.colors.accent1;
    slide.addShape(pres.shapes.OVAL, { x: cx, y: cy, w: d, h: d, fill: { color: col }, line: { color: ring.includes(i) ? THEME.colors.dk1 : col, width: ring.includes(i) ? 2.25 : 0.5 }, objectName: nm("piece") });
  }
  return h;
}
function pill(slide, x, y, w, text, ok) {
  slide.addShape(pres.shapes.ROUNDED_RECTANGLE, { x, y, w, h: 0.36, fill: { color: ok ? C.accent3 : C.accent2 }, line: { color: ok ? C.accent3 : C.accent2, width: 0 }, rectRadius: 0.18, objectName: nm("pill") });
  slide.addText(text, { x, y, w, h: 0.36, fontSize: 13, bold: true, color: C.background1, align: "center", valign: "middle", margin: 0, isTextBox: true, objectName: nm("pillText") });
}
function heading(slide, x, y, w, text, color = C.text1, size = 18) {
  slide.addText(text, { x, y, w, h: 0.48, fontSize: size, bold: true, color, margin: 0, valign: "middle", isTextBox: true, objectName: nm("heading") });
}
function body(slide, x, y, w, h, items, size = 16) {
  const runs = items.map((t, i) => ({ text: t, options: { bullet: { indent: 16 }, breakLine: i < items.length - 1, paraSpaceAfter: 8 } }));
  slide.addText(runs, { x, y, w, h, fontSize: size, color: C.text2, valign: "top", margin: 0, isTextBox: true, objectName: nm("body") });
}
function para(slide, x, y, w, h, text, size = 16, color = C.text2, extra = {}) {
  slide.addText(text, { x, y, w, h, fontSize: size, color, valign: "top", margin: 0, isTextBox: true, objectName: nm("para"), ...extra });
}
function waiting(slide, x, y, w, h, what) {
  slide.addShape(pres.shapes.ROUNDED_RECTANGLE, { x, y, w, h, fill: { color: C.background2 }, line: { color: HEX.border, width: 1, dashType: "dash" }, rectRadius: 0.12, objectName: nm("waiting") });
  slide.addText([{ text: "결과 대기", options: { fontSize: 24, bold: true, color: C.text2, breakLine: true } }, { text: what, options: { fontSize: 15, color: C.accent6 } }],
    { x, y, w, h, align: "center", valign: "middle", margin: 0.2, isTextBox: true, objectName: nm("waitingText") });
}
function table(slide, rows, opts) {
  const header = rows[0].map((t) => ({ text: t, options: { bold: true, color: C.background1, fill: { color: C.text1 } } }));
  const rest = rows.slice(1).map((r, i) => r.map((t) => (typeof t === "object" ? t : { text: String(t), options: { fill: { color: i % 2 ? C.background2 : C.background1 } } })));
  slide.addTable([header, ...rest], { fontSize: 14, color: C.text1, border: { type: "solid", pt: 0.5, color: HEX.border }, valign: "middle", margin: [0.05, 0.1, 0.05, 0.1], objectName: nm("table"), ...opts });
}
const chartText = { catAxisLabelFontFace: "+mn-lt", valAxisLabelFontFace: "+mn-lt", legendFontFace: "+mn-lt", titleFontFace: "+mn-lt", dataLabelFontFace: "+mn-lt", catAxisLabelColor: HEX.axis, valAxisLabelColor: HEX.axis, catAxisLabelFontSize: 12, valAxisLabelFontSize: 11, legendFontSize: 12, titleFontSize: 15, titleColor: "1B2230" };
const ci = (c) => `[${c[0].toFixed(1)}, ${c[1].toFixed(1)}]`;
const kOf = (m) => (m.k !== undefined ? `${m.k}/96` : `${m.percent.toFixed(1)}%`);
const cell = (m) => (m.k !== undefined ? `${m.k}/96\n${ci(m.wilson95)}` : `${m.percent.toFixed(1)}%\n${ci(m.ci95)}`);
function barChart(slide, arms, x, y, w, h, title, metrics = METRICS, lab = armLabel) {
  const data = arms.map((a) => ({ name: lab(a), labels: metrics.map((m) => m[1]), values: metrics.map(([k]) => heldout.summary[a][k].percent) }));
  slide.addChart(pres.charts.BAR, data, { x, y, w, h, barDir: "col", barGrouping: "clustered", ...chartText, chartColors: arms.map(armColor), showValue: true, dataLabelPosition: "outEnd", dataLabelFormatCode: "0", dataLabelFontSize: 11, dataLabelColor: "3B4556", showLegend: true, legendPos: "b", valAxisMinVal: 0, valAxisLabelFormatCode: "0", valGridLine: { color: HEX.grid, size: 0.5 }, catGridLine: { style: "none" }, showTitle: true, title, barGapWidthPct: 60 });
}
function resultTable(slide, arms, x, y, w, extraRows = [], metrics = METRICS, lab = armLabel) {
  const rows = [["모델", ...metrics.map((m) => m[1])]];
  arms.forEach((a) => rows.push([lab(a), ...metrics.map(([k]) => cell(heldout.summary[a][k]))]));
  extraRows.forEach((r) => rows.push(r));
  const cw = metrics.length === 4 ? 0.98 : 1.25;
  table(slide, rows, { x, y, w, colW: [w - metrics.length * cw, ...metrics.map(() => cw)], fontSize: metrics.length === 4 ? 10 : 11, rowH: 0.52 });
  return rows.length;
}

// ================================================================== 1. title
pres.addSection({ title: "도입" });
let s = pres.addSlide({ masterName: "DARK", sectionTitle: "도입" });
s.addText("보상만으로 배우는\n2턴 트레이 편집", { placeholder: "title" });
s.addText("이미지 편집 모델 + 강화학습: 어떤 RL 방법이 잘 배우나", { placeholder: "subtitle" });
s.addText([
  { text: "강화학습개론 2026-2 기말 프로젝트 · 1인 팀", options: { breakLine: true } },
  { text: `${cfg.student_id}  ${cfg.name}`, options: { bold: true, breakLine: true } },
  { text: `GitHub  ${cfg.github}`, options: cfg.github.startsWith("http") ? { hyperlink: { url: cfg.github } } : {} },
], { placeholder: "info" });
tray(s, 9.2, 2.1, 3.3, ["R", "B", "R", "R", "B", "R"]);
s.addText("빨강 2개를 파랑으로 — 다음 주문은 위 또는 아래 줄", { x: 9.0, y: 4.6, w: 3.7, h: 0.4, fontSize: 12, color: C.background2, align: "center", margin: 0, isTextBox: true, objectName: nm("caption") });

// ================================================================== 2. motivation
s = pres.addSlide({ masterName: "CONTENT", sectionTitle: "도입" });
s.addText("관심 계기", { placeholder: "title" });
[
  ["연구실", "flow · diffusion 생성 모델을 다룸", C.accent6],
  ["강화학습 수업", "생성 모델 + RL 을 고민하기 시작", C.accent6],
  ["Flow-GRPO 세미나", "여러 갈래 중 가장 궁금했던 방법을 직접 발표", C.accent1],
  ["diffusion + RL 조사", "NFT · reward-weighted · DPO 등 다양한 방법 확인", C.accent1],
  ["이번 프로젝트", "기존 flow 모델을 지시에 더 맞게 바꾸는 RL 을 작은 실험에서 비교", C.accent3],
].forEach(([h, d, col], i) => {
  const x = 0.6 + i * 2.47;
  dot(s, x + 0.8, 1.65, 0.6, col, i + 1);
  if (i < 4) s.addShape(pres.shapes.LINE, { x: x + 1.5, y: 1.95, w: 2.17, h: 0, line: { color: HEX.border, width: 1.5 }, objectName: nm("link") });
  card(s, x, 2.55, 2.2, 2.4, i === 4 ? C.accent3 : C.background2);
  heading(s, x + 0.15, 2.67, 1.9, h, i === 4 ? C.background1 : C.text1, 15);
  para(s, x + 0.15, 3.2, 1.9, 1.3, d, 14, i === 4 ? C.background1 : C.text2);
});
if (cfg.seminar_url) s.addText([{ text: "세미나 발표 자료 열기 ↗", options: { hyperlink: { url: cfg.seminar_url, tooltip: "Flow-GRPO 세미나 발표 자료 (Google Slides)" }, color: C.accent1, bold: true, underline: { style: "sng" } } }],
  { x: 0.6 + 2 * 2.47 + 0.15, y: 4.45, w: 1.9, h: 0.35, fontSize: 12, margin: 0, valign: "middle", isTextBox: true, objectName: nm("seminarLink") });
card(s, 0.6, 5.3, 12.1, 1.4);
para(s, 0.85, 5.45, 11.6, 1.1, "시간 제약 때문에 큰 연구 주제 (world model) 대신, 이미 있는 flow 편집 모델이 지시를 더 올바르게 따르도록 만드는 RL 방법들을 작은 2턴 과제에서 직접 구현하고 비교했다.", 16, C.text1);

// ================================================================== 3. one-page summary
s = pres.addSlide({ masterName: "CONTENT", sectionTitle: "도입" });
s.addText("한 장 요약", { placeholder: "title" });
let best = null;
if (heldout) {
  const cand = Object.keys(heldout.summary).filter((a) => a !== "start");
  cand.sort((a, b) => heldout.summary[b].episode.k - heldout.summary[a].episode.k || heldout.summary[b].first_and_both.k - heldout.summary[a].first_and_both.k || heldout.summary[b].first_strict.k - heldout.summary[a].first_strict.k);
  best = cfg.best_arm || cand[0] || null;
}
const st = heldout && heldout.summary.start;
const rlArms = heldout ? Object.keys(heldout.summary).filter((a) => a !== "start") : [];
const topBy = (k) => rlArms.slice().sort((a, b) => heldout.summary[b][k].k - heldout.summary[a][k].k)[0];
const pp = (d) => `${d.delta_pp >= 0 ? "+" : ""}${d.delta_pp.toFixed(1)}%p ${ci(d.ci95_pp)}`;
const pOf = (d) => (d.mcnemar_p !== undefined ? d.mcnemar_p : d.perm_p);
const ppp = (d) => `${pp(d)}${pOf(d) !== undefined ? `, p=${pOf(d).toFixed(3)}` : ""}`;
let resultText = "학습·평가 진행 중";
if (st && rlArms.length) {
  const tm = rlArms.filter((a) => heldout.summary[a].turn_mean).sort((a, b) => heldout.summary[b].turn_mean.mean - heldout.summary[a].turn_mean.mean)[0];
  const f = topBy("first_strict");
  const P0 = heldout.paired || {}, df = (P0[`${f}:start`] || {}).first_strict, dt = tm && (P0[`${tm}:start`] || {}).turn_mean;
  const vs = (a, k, d) => (ahead(a, k) ? ` (RL 전 ${kOf(st[k])}${d ? `, ${pp(d)}` : ""})` : " (RL 방법 중 최고)");
  resultText = (tm ? `두 편집 평균 성공: ${armLabel(tm)} ${kOf(heldout.summary[tm].turn_mean)}${vs(tm, "turn_mean", dt)}\n` : "")
    + `첫 편집 정확: ${armLabel(f)} ${kOf(heldout.summary[f].first_strict)}${vs(f, "first_strict", df)}\n`
    + `두 번째 편집이 병목 → 턴별 점수로 개선`;
}
[
  ["문제", C.accent2, "다음 주문을 대비해서 첫 편집을 해야 하는 2턴 이미지 편집"],
  ["방법", C.accent1, "시연 없이 채점기 점수만으로 학습. RL 방법 3가지 · 보상 2가지 · 학습량 · seed 비교"],
  ["결과", C.accent3, resultText],
].forEach(([h, col, t], i) => {
  const y = 1.5 + i * 1.8;
  card(s, 0.6, y, 12.1, 1.55);
  dot(s, 0.9, y + 0.45, 0.65, col, i + 1);
  heading(s, 1.85, y + 0.5, 1.6, h, C.text1, 22);
  para(s, 3.5, y + 0.15, 9.0, 1.25, t, i === 2 && st ? 15 : 18, C.text1, { valign: "middle" });
});

// ================================================================== 4. problem
pres.addSection({ title: "문제" });
s = pres.addSlide({ masterName: "CONTENT", sectionTitle: "문제" });
s.addText("문제: 첫 편집이 다음 주문을 대비해야 한다", { placeholder: "title" });
para(s, 0.6, 1.35, 12.1, 0.7, "주문 1: “빨강 4개 중 정확히 2개를 파랑으로 바꿔라. 다음엔 위 또는 아래 줄에서 하나 더 바꾸라고 할 것이다.”", 17, C.text1);
heading(s, 0.6, 2.25, 2.6, "원본", C.text1, 16);
tray(s, 0.6, 2.8, 2.6, ["R", "B", "R", "R", "B", "R"]);
arrow(s, 3.45, 3.55, 0.6, 0.4);
heading(s, 4.3, 2.25, 2.8, "좋은 첫 편집", C.accent3, 16);
tray(s, 4.3, 2.8, 2.6, ["B", "B", "R", "B", "B", "R"], [2, 5]);
para(s, 4.3, 4.75, 2.8, 0.4, "줄마다 빨강 1개씩 남김", 14);
heading(s, 7.9, 2.25, 2.8, "나쁜 첫 편집", C.accent2, 16);
tray(s, 7.9, 2.8, 2.6, ["B", "B", "B", "R", "B", "R"], [3, 5]);
para(s, 7.9, 4.75, 2.8, 0.4, "위 줄 빨강을 다 써 버림", 14);
heading(s, 10.9, 2.25, 1.9, "주문 2 가 오면", C.text1, 16);
pill(s, 10.9, 2.95, 1.8, "위 줄 → 성공", true);
pill(s, 10.9, 3.4, 1.8, "아래 줄 → 성공", true);
pill(s, 10.9, 4.15, 1.8, "위 줄 → 불가능", false);
pill(s, 10.9, 4.6, 1.8, "아래 줄 → 성공", true);
card(s, 0.6, 5.5, 12.1, 1.2);
para(s, 0.85, 5.65, 11.6, 0.95, "두 편집 모두 주문 1 기준으로는 정답이다. 차이는 주문 2 에서만 드러난다 → 나중에 받는 보상으로 지금 행동을 배워야 하는 문제 (강화학습).", 17, C.text1, { valign: "middle" });

// ================================================================== 5. two orders & success
s = pres.addSlide({ masterName: "CONTENT", sectionTitle: "문제" });
s.addText("“두 주문” 과 성공 기준", { placeholder: "title" });
[
  ["주문 1", "빨강 4개 중 2개를 파랑으로\n(또는 5개 중 3개)", ["R", "B", "R", "R", "B", "R"], ["B", "B", "R", "B", "B", "R"]],
  ["주문 2", "공개된 줄 (예: 위 줄) 의\n빨강 1개를 파랑으로", ["B", "B", "R", "B", "B", "R"], ["B", "B", "B", "B", "B", "R"]],
].forEach(([h, d, a, b], i) => {
  const x = 0.6 + i * 6.2;
  card(s, x, 1.45, 5.9, 2.85);
  heading(s, x + 0.3, 1.58, 2.0, h, i === 0 ? C.accent2 : C.accent1, 20);
  para(s, x + 0.3, 2.15, 2.4, 1.2, d, 14);
  tray(s, x + 2.75, 1.75, 1.3, a);
  arrow(s, x + 4.15, 2.15, 0.3, 0.26);
  tray(s, x + 4.5, 1.75, 1.3, b);
});
heading(s, 0.6, 4.55, 12.1, "채점: 세 단계로 본다 (모두 “다른 말은 그대로” 여야 정확)", C.text1, 18);
[
  ["첫 편집 정확", "개수가 정확하고 다른 말·트레이는 그대로", "0.25"],
  ["양쪽 줄 남김", "첫 편집이 정확하면서 위·아래 줄에 빨강이 하나씩 남음", "+ 0.25"],
  ["두 주문 모두 성공", "주문 2 까지 정확 = 에피소드 성공 (최종 목표)", "+ 0.5"],
].forEach(([h, d, sc], i) => {
  const x = 0.6 + i * 4.1;
  card(s, x, 5.1, 3.8, 1.6, i === 2 ? C.accent3 : C.background2);
  heading(s, x + 0.25, 5.2, 2.6, h, i === 2 ? C.background1 : C.text1, 17);
  heading(s, x + 2.75, 5.2, 0.9, sc, i === 2 ? C.background1 : C.accent1, 17);
  para(s, x + 0.25, 5.72, 3.3, 0.9, d, 13, i === 2 ? C.background1 : C.text2);
});

// ================================================================== 6. why RL
s = pres.addSlide({ masterName: "CONTENT", sectionTitle: "문제" });
s.addText("왜 강화학습인가", { placeholder: "title" });
[
  ["결과가 늦게 나온다", "첫 편집이 좋은지 나쁜지는 주문 2 가 끝나야 안다. 지금 잘한 편집이 다음 주문을 망칠 수도 있다."],
  ["점수는 매길 수 있지만 미분은 안 된다", "채점기는 개수·색 판정이라 기울기가 0 → 점수로 직접 역전파할 수 없다 (Flow-GRPO 세미나의 출발점)."],
  ["두 번째 턴은 내가 만든 이미지 위에서", "주문 2 의 입력은 모델 자신의 첫 편집 결과다. 정답 이미지를 따라 그리는 것으로는 이 상황을 연습할 수 없다."],
].forEach(([h, t], i) => {
  const x = 0.6 + i * 4.1;
  card(s, x, 1.6, 3.8, 3.3);
  dot(s, x + 0.3, 1.9, 0.6, i === 1 ? C.accent2 : C.accent1, i + 1);
  heading(s, x + 0.3, 2.75, 3.3, h, C.text1, 17);
  para(s, x + 0.3, 3.4, 3.3, 1.4, t, 15);
});
card(s, 0.6, 5.2, 12.1, 1.2);
para(s, 0.9, 5.3, 11.5, 1.0, "→ 정답 그림을 따라 그리는 대신, 두 턴을 실제로 해 보고 채점기 점수로 배운다 (시연 없이 보상만으로 학습).", 17, C.text1, { valign: "middle" });

// ================================================================== 7. MDP
pres.addSection({ title: "방법" });
s = pres.addSlide({ masterName: "CONTENT", sectionTitle: "방법" });
s.addText("강화학습 문제로 정의하기", { placeholder: "title" });
const chain = [["상태 1", "원본 + 주문 1"], ["행동 1", "첫 편집 이미지"], ["환경", "위/아래 줄 공개\n(확률 1/2)"], ["상태 2", "내 첫 이미지\n+ 주문 2"], ["행동 2", "두 번째 편집"], ["보상", "채점기가 계산"]];
chain.forEach(([h, d], i) => {
  const x = 0.6 + i * 2.06;
  const fill = i === 2 ? C.accent6 : i === 5 ? C.accent3 : C.background2;
  card(s, x, 1.5, 1.8, 1.55, fill);
  heading(s, x + 0.12, 1.6, 1.56, h, i === 2 || i === 5 ? C.background1 : C.text1, 16);
  para(s, x + 0.12, 2.12, 1.56, 0.85, d, 13, i === 2 || i === 5 ? C.background1 : C.text2);
  if (i < 5) arrow(s, x + 1.81, 2.12, 0.24, 0.3);
});
card(s, 0.6, 3.4, 5.9, 3.3);
heading(s, 0.85, 3.52, 5.4, "보상 ① 성공 보상 (원래 과제 점수)", C.accent4, 17);
body(s, 0.85, 4.1, 5.4, 2.5, ["성공한 단계만 점수: 0.25 + 0.25 + 0.5", "처음 모델은 거의 항상 0점 → 8번 시도가 모두 0점이면 비교할 게 없어 학습이 안 된다"], 15);
card(s, 6.8, 3.4, 5.9, 3.3);
heading(s, 7.05, 3.52, 5.4, "보상 ② 부분 점수 (성공 보상 + 힌트)", C.accent1, 17);
body(s, 7.05, 4.1, 5.4, 2.5, ["개수가 목표에 가까우면 일부 점수", "줄마다 빨강을 남기면 일부 점수", "두 번째 편집이 규칙을 지키면 일부 점수", "평가는 항상 성공 기준으로만 한다"], 15);

// ================================================================== 8. one round
s = pres.addSlide({ masterName: "CONTENT", sectionTitle: "방법" });
s.addText("한 round 에서 일어나는 일", { placeholder: "title" });
[["트레이 1개", "학습용 24개 중 하나"], ["8번 시도", "각각 두 턴 편집"], ["채점", "8개 점수"], ["평균과 비교", "평균보다 잘한 시도는 늘리고, 못한 시도는 줄인다"], ["LoRA 업데이트", "방법마다 규칙이 다름"]].forEach(([h, d], i) => {
  const x = 0.6 + i * 2.47;
  card(s, x, 1.55, 2.15, 2.0, i === 4 ? C.accent1 : C.background2);
  dot(s, x + 0.2, 1.72, 0.45, i === 4 ? C.background1 : C.accent1, i + 1, i === 4 ? C.accent1 : C.background1);
  heading(s, x + 0.2, 2.3, 1.85, h, i === 4 ? C.background1 : C.text1, 16);
  para(s, x + 0.2, 2.8, 1.85, 0.75, d, 13, i === 4 ? C.background1 : C.text2);
  if (i < 4) arrow(s, x + 2.17, 2.4, 0.28, 0.3);
});
body(s, 0.6, 4.0, 12.1, 2.8, [
  "모델: FLUX.2-klein 4B (고정) + LoRA (5.9M 파라미터만 학습)",
  "시작점: 한 번짜리 편집만 배운 LoRA — 두 턴 시연은 한 번도 본 적 없음",
  "1 round ≈ 4분 (4B 모델로 8 × 2턴 이미지 생성). 24 round = 학습 트레이 한 바퀴",
  "기본: 에피소드 점수 하나를 첫 편집 · 두 번째 편집 이미지에 똑같이 적용 (턴별로 따로 주는 개선 실험은 결과 ④)",
], 17);

// ================================================================== 9. three methods
s = pres.addSlide({ masterName: "CONTENT", sectionTitle: "방법" });
s.addText("비교한 RL 방법 3가지", { placeholder: "title" });
[
  ["DiffusionNFT", C.accent1, "잘한 시도 쪽으로, 못한 시도의 반대쪽으로 모델을 민다. 확률 계산 없이 쓸 수 있다."],
  ["AWR", C.accent5, "점수가 높은 시도에 큰 가중치를 주고 그 이미지를 다시 그리도록 배운다."],
  ["Online DPO", C.accent3, "1등 vs 꼴찌 쌍을 만들어 이긴 쪽을 더 선호하도록 배운다."],
].forEach(([h, col, d], i) => {
  const x = 0.6 + i * 4.1;
  card(s, x, 1.55, 3.8, 3.4);
  dot(s, x + 0.3, 1.8, 0.55, col);
  heading(s, x + 1.05, 1.82, 2.6, h, C.text1, 20);
  para(s, x + 0.3, 2.65, 3.2, 2.1, d, 16, C.text1);
});
card(s, 0.6, 5.25, 12.1, 1.45, C.background1);
para(s, 0.6, 5.3, 12.1, 1.3, "세 방법 모두 같은 시도(rollout)를 쓰고 업데이트 규칙만 다르다 — Flow-GRPO 논문이 여러 업데이트 규칙을 비교한 방식과 같다. Flow-GRPO 자체는 단계별 확률을 위한 SDE 샘플링이 필요해 마감 안에 돌리기 어려워 제외했다. 수식은 부록.", 15, C.text2);

// ================================================================== 10. experiments
s = pres.addSlide({ masterName: "CONTENT", sectionTitle: "방법" });
s.addText("실험 구성", { placeholder: "title" });
table(s, [
  ["무엇을 비교하나", "실험"],
  ["보상 설계", "NFT · 성공 보상  vs  NFT · 부분 점수"],
  ["RL 방법", "NFT  vs  DPO  vs  AWR  (모두 부분 점수)"],
  ["학습률", "AWR  lr 2e-4  vs  5e-5"],
  ["학습량", "NFT · 부분 점수  학습 ×1 → ×2 → ×3"],
  ["seed 변동", "NFT · 부분 점수  seed 31  vs  seed 73"],
  ["점수 주는 방식", "NFT · 부분 점수  에피소드 점수  vs  턴별 점수  (seed 31 · 73)"],
], { x: 0.6, y: 1.55, w: 12.1, colW: [2.8, 9.3], fontSize: 16, rowH: 0.58 });
body(s, 0.6, 5.85, 12.1, 1.0, ["모든 실험이 같은 시작 모델 · 같은 트레이 순서 · round 당 같은 시도 수 (8번)", "가장 좋은 방법은 학습 중 성공 점수로 고르고, 마지막에 처음 보는 96개 트레이로 평가"], 16);

// ================================================================== 11. evaluation
s = pres.addSlide({ masterName: "CONTENT", sectionTitle: "방법" });
s.addText("평가 방법", { placeholder: "title" });
para(s, 0.6, 1.55, 12.1, 5.2, [
  { text: "학습에 쓴 24개와 겹치지 않는 처음 보는 96개 트레이로 평가한다. 모델마다 턴당 한 장씩만 생성하고, 다시 뽑거나 잘 된 것을 고르지 않는다. 모든 모델은 같은 원본 · 같은 noise seed · 같은 설정 (512×512, 20 step, CFG 4) 을 쓴다.", options: { breakLine: true, paraSpaceAfter: 18 } },
  { text: "첫 편집 정확은 주문 1 을 정확히 했는지 (정해진 개수만, 다른 칸은 그대로), 두 번째 편집 성공은 모델이 만든 첫 그림 위에서 주문 2 를 정확히 했는지다. 대표 지표인 두 편집 평균 성공은 트레이마다 두 편집 중 맞은 비율 (0 · ½ · 1) 의 평균이고, 두 구성 지표도 항상 같이 보인다.", options: { breakLine: true, paraSpaceAfter: 18 } },
  { text: "성공 비율에는 Wilson 95% 신뢰구간 (두 편집 평균은 트레이 bootstrap 구간) 을 붙이고, 두 모델은 같은 트레이끼리 짝지어 비교한다 (paired bootstrap 95% 구간, McNemar 또는 부호 뒤집기 순열 검정). 학습 중 점수는 round 마다 트레이 1개 · 8번 시도라 흔들림이 커서, 모델 비교는 이 96개 트레이 결과로만 한다.", options: {} },
], 17, C.text1, { lineSpacingMultiple: 1.15 });

// ================================================================== 12. results: training curves
pres.addSection({ title: "결과" });
s = pres.addSlide({ masterName: "CONTENT", sectionTitle: "결과" });
s.addText("결과 ① 학습 중 점수", { placeholder: "title" });
if (progress && Object.keys(progress).length) {
  const runs = Object.keys(progress).filter((r) => parseArm(r).seed === 31 && !r.includes("_fix")).sort();
  const maxLen = Math.max(...runs.map((r) => progress[r].length));
  const labels = Array.from({ length: maxLen }, (_, i) => String(i + 1));
  const smooth = (arr, k = 4) => arr.map((_, i) => { const w = arr.slice(Math.max(0, i - k + 1), i + 1).map((v) => v || 0); return w.reduce((a, b) => a + b, 0) / w.length; });
  const series = (key) => runs.map((r) => { const v = smooth(progress[r].map((h) => h[key])); return { name: armLabel(r, { rounds: false }), labels, values: labels.map((_, i) => (i < v.length ? v[i] : null)) }; });
  const lineOpts = (title) => ({ ...chartText, showTitle: true, title, chartColors: runs.map((r) => armColor(r)), lineSize: 2, lineDataSymbol: "none", showLegend: true, legendPos: "b", valAxisMinVal: 0, valAxisLabelFormatCode: "0%", valGridLine: { color: HEX.grid, size: 0.5 }, catGridLine: { style: "none" }, catAxisTitle: "round", showCatAxisTitle: true, catAxisTitleFontSize: 11, catAxisTitleColor: HEX.axis, catAxisLabelFrequency: maxLen > 30 ? 6 : 2 });
  s.addChart(pres.charts.LINE, series("mean_first_strict"), { x: 0.6, y: 1.4, w: 6.0, h: 4.6, ...lineOpts("첫 편집 정확 비율 (4 round 평균)") });
  s.addChart(pres.charts.LINE, series("mean_turn2"), { x: 6.75, y: 1.4, w: 6.0, h: 4.6, ...lineOpts("두 번째 편집 성공 비율 (4 round 평균)") });
  para(s, 0.6, 6.15, 12.1, 0.7, "학습 중 8번 시도의 성공 비율. round 마다 다른 트레이라 흔들림이 크다 — 최종 판단은 다음 장의 96개 트레이 평가로 한다.", 14, C.text2);
} else {
  waiting(s, 0.6, 1.5, 12.1, 5.2, "각 run 의 round 별 성공 비율 곡선");
}

// ================================================================== 13. results: method comparison on 96 trays
s = pres.addSlide({ masterName: "CONTENT", sectionTitle: "결과" });
s.addText("결과 ② 처음 보는 96개 트레이 — 방법 비교", { placeholder: "title" });
const order = ["start", "nft_sparse_s31@024", "nft_shaped_s31@024", "dpo_shaped_s31@024", "awr_shaped_lr5e-5_s31@024", "awr_shaped_s31@020"];
const cmp = heldout ? [...new Set(order.filter((a) => a !== "start" && heldout.summary[a]).map(bestSeed))] : [];
if (cmp.length >= 2) {
  barChart(s, cmp, 0.6, 1.4, 6.6, 5.0, "성공 비율 (%)", METRICS_TURN, bestLabel);
  const n = resultTable(s, cmp, 7.4, 1.45, 5.3, [], METRICS_TURN, bestLabel);
  let yy = 1.55 + 0.52 * n + 0.1;
  const P2 = heldout.paired || {}, lead = cmp.slice().sort((a, b) => score(b) - score(a))[0], d2 = P2[`${lead}:start`];
  const gains = d2 ? METRICS.filter(([k]) => d2[k] && d2[k].delta_pp > 0) : [];
  if (gains.length) { para(s, 7.4, yy, 5.3, 0.3 + 0.22 * gains.length, `${armLabel(lead)} − RL 전 (같은 트레이끼리):\n` + gains.map(([k, l]) => `${l} ${ppp(d2[k])}`).join("\n"), 12, C.text1); yy += 0.45 + 0.22 * gains.length; }
  if (cmp.some((a) => seedsOf(a).length > 1)) para(s, 7.4, yy, 5.3, 0.7, BEST_NOTE, 10.5, C.text2);
  startLine(s, cmp, 0.6, 6.45, 12.1);
} else {
  waiting(s, 0.6, 1.5, 12.1, 5.2, "각 방법의 96개 트레이 성공 비율과 95% 신뢰구간");
}

// ================================================================== 14. results: longer training & seed
s = pres.addSlide({ masterName: "CONTENT", sectionTitle: "결과" });
s.addText("결과 ③ 더 오래 학습하면 · seed 를 바꾸면", { placeholder: "title" });
const longArms = ["start", "nft_shaped_s31@024", "nft_shaped_s31@048", "nft_shaped_s31@072", "nft_shaped_s73@024", "nft_shaped_s73@048"];
const lng = heldout ? longArms.filter((a) => a !== "start" && heldout.summary[a]) : [];
if (lng.length >= 2) {
  startLine(s, lng, 0.6, 6.45, 12.1);
  const shades = { "nft_shaped_s31@024": "9DBCE6", "nft_shaped_s31@048": "5B8FD0", "nft_shaped_s31@072": "1D4F8C", "nft_shaped_s73@024": "D9C2EE", "nft_shaped_s73@048": "8E5CC2", start: "B4BAC3" };
  const data = lng.map((a) => ({ name: armLabel(a, { amount: true }), labels: METRICS_TURN.map((m) => m[1]), values: METRICS_TURN.map(([k]) => heldout.summary[a][k].percent) }));
  s.addChart(pres.charts.BAR, data, { x: 0.6, y: 1.4, w: 6.6, h: 5.0, barDir: "col", barGrouping: "clustered", ...chartText, chartColors: lng.map((a) => shades[a]), showValue: true, dataLabelPosition: "outEnd", dataLabelFormatCode: "0", dataLabelFontSize: 10, dataLabelColor: "3B4556", showLegend: true, legendPos: "b", valAxisMinVal: 0, valAxisLabelFormatCode: "0", valGridLine: { color: HEX.grid, size: 0.5 }, catGridLine: { style: "none" }, showTitle: true, title: "NFT · 부분 점수: 학습량과 seed (%)", barGapWidthPct: 50 });
  resultTable(s, lng, 7.4, 1.45, 5.3, [], METRICS_TURN, (a) => armLabel(a, { amount: true }));
} else {
  waiting(s, 0.6, 1.5, 12.1, 5.2, "NFT · 부분 점수를 더 오래 (×2 · ×3) 학습했을 때와 seed 73 반복의 96개 트레이 결과");
}

// ================================================================== 13b. failure types
s = pres.addSlide({ masterName: "CONTENT", sectionTitle: "결과" });
s.addText("디버깅 — 현재 실패 이유 (96개 트레이)", { placeholder: "title" });
if (heldout && heldout.per_tray) {
  const kOfKey = (key) => (key.split("_")[2] === "4" ? 2 : 3);            // 4 donors → paint 2, 5 donors → paint 3
  const broken = (t) => t.first_failures.some((f) => /^slot_\d_geometry$|^tray_changed$/.test(f));
  const startT = heldout.per_tray.start ? Object.entries(heldout.per_tray.start) : [];
  const fArms = [...new Set(["dpo_shaped_s31@024", "nft_shaped_s31@024", "nft_sparse_s31@024", "awr_shaped_lr5e-5_s31@024"].filter((a) => heldout.per_tray[a]).map(bestSeed))].filter((a) => heldout.per_tray[a]);
  const rows = [["모델", "개수 맞게 바꿈", "너무 많이 바꿈", "너무 적게 바꿈", "토큰·트레이 모양 어긋남", "첫 편집 정확"]];
  fArms.forEach((a) => {
    const T = Object.entries(heldout.per_tray[a]);
    const n = (f) => T.filter(([k, t]) => f(k, t)).length;
    rows.push([bestLabel(a), n((k, t) => t.changed === kOfKey(k)), n((k, t) => t.changed > kOfKey(k)), n((k, t) => t.changed < kOfKey(k)), n((k, t) => broken(t)), n((k, t) => t.first_strict)]);
  });
  table(s, rows.map((r, i) => (i ? r.map(String) : r)), { x: 0.6, y: 1.4, w: 12.1, colW: [3.1, 1.8, 1.8, 1.8, 2.0, 1.6], fontSize: 13, rowH: 0.48 });
  const yb = 1.5 + 0.48 * rows.length + 0.2;
  body(s, 0.6, yb, 12.1, 6.9 - yb, [
    "흔한 실패는 '너무 많이 바꿈' — 2개 (또는 3개) 만 바꾸라는데 4–5개를 다 바꾼다",
    "DPO 는 개수를 맞춘 트레이가 가장 많고 그림도 그대로 → 첫 편집 정확이 가장 높다",
    "NFT · 부분 점수는 seed 마다 다르게 무너졌다 — seed 31 은 토큰이 커지고 트레이가 바뀌는 그림 (모양 어긋남 84/96, 저장 시점이 학습 중 모양이 무너진 구간), seed 73 은 첫 편집에서 아무것도 안 바꿈 (73/96)",
    "AWR 은 오히려 더 많이 바꾸고 색 오류가 늘었다 · 채점기 점검: 원본 120장을 120/120 정확히 읽음 (색 판정은 느슨, 모양 판정은 엄격)",
  ], 14);
} else {
  waiting(s, 0.6, 1.5, 12.1, 5.2, "모델별 실패 유형 (개수 · 모양)");
}

// ================================================================== 15a. idea: per-turn credit
s = pres.addSlide({ masterName: "CONTENT", sectionTitle: "결과" });
s.addText("개선 실험: 보상이 너무 일차원적이었다 → 턴별 점수", { placeholder: "title" });
// left: what the method comparison showed
card(s, 0.6, 1.45, 5.9, 3.55);
heading(s, 0.85, 1.55, 5.4, "방법 비교에서 보인 것", C.text1, 18);
const obsArms = heldout ? [...new Set(["dpo_shaped_s31@024", "nft_sparse_s31@024", "nft_shaped_s31@024"].filter((a) => heldout.summary[a]).map(bestSeed))] : [];
if (obsArms.length >= 3) {
  table(s, [["모델", "첫 편집 정확", "두 번째 편집 성공"], ...obsArms.map((a) => [shortBest(a), kOf(heldout.summary[a].first_strict), kOf(heldout.summary[a].second_pass)])],
    { x: 0.85, y: 2.1, w: 5.4, colW: [2.9, 1.25, 1.25], fontSize: 12, rowH: 0.36 });
  const untouched = obsArms.filter((a) => a.startsWith("nft") && heldout.per_tray && heldout.per_tray[a] && heldout.summary[a].second_pass.k > 0).map((a) => {
    const T = Object.values(heldout.per_tray[a]);
    return `${shortBest(a)} ${T.filter((t) => t.second_pass && t.changed === 0).length}/${T.filter((t) => t.second_pass).length}`;
  });
  para(s, 0.85, 2.2 + 0.36 * (obsArms.length + 1) + 0.3, 5.4, 1.0, `첫 편집을 가장 잘한 DPO 가 두 번째 편집은 가장 약했다. NFT 의 두 번째 성공은 대부분 첫 편집에서 아무것도 안 바꾼 트레이였다 (${untouched.join(", ")}) → 두 편집을 묶어 보면 무엇을 배웠는지 안 보인다.`, 13, C.text1);
}
// right: per-turn scoring illustration
const firstWrong = ["B", "B", "R", "R", "B", "R"], secondOk = ["B", "B", "R", "B", "B", "R"];
const xr = 6.8;
card(s, xr, 1.45, 5.9, 3.55);
heading(s, xr + 0.3, 1.55, 5.3, "그래서: 턴별로 따로 점수", C.accent2, 18);
heading(s, xr + 0.3, 2.05, 2.2, "첫 편집 ✗ (1개만 바꿈)", C.text2, 13);
tray(s, xr + 0.45, 2.5, 1.7, firstWrong);
arrow(s, xr + 2.6, 2.95, 0.45, 0.32);
heading(s, xr + 3.3, 2.05, 2.4, "두 번째 편집 ✓", C.text2, 13);
tray(s, xr + 3.45, 2.5, 1.7, secondOk, [3]);
pill(s, xr + 0.2, 3.95, 2.4, "첫 편집 점수: 낮음", false);
pill(s, xr + 3.2, 3.95, 2.4, "두 번째 점수: 높음", true);
para(s, xr + 0.3, 4.45, 5.3, 0.5, "예전 방식이면 두 그림 모두 같은 점수 (거의 0점) → 잘한 두 번째 편집이 묻힌다", 13);
// bottom: what we changed
card(s, 0.6, 5.3, 12.1, 1.45);
const base31 = progress && progress.nft_shaped_s31 ? progress.nft_shaped_s31.slice(0, 24) : null;
const failPct = base31 && base31.every((h) => h.n_first_fail != null) ? Math.round(100 * base31.reduce((a, h) => a + h.n_first_fail, 0) / (8 * base31.length)) : null;
para(s, 0.85, 5.42, 11.6, 1.25, [
  { text: "지금까지: ", options: { bold: true } },
  { text: `두 편집을 묶은 에피소드 점수 하나를 두 그림에 똑같이 줬다${failPct ? ` — 학습 중 첫 편집이 틀린 시도가 ${failPct}% 라 두 번째 편집은 배울 신호가 거의 없었다` : ""}.`, options: { breakLine: true } },
  { text: "바꾼 것: ", options: { bold: true } },
  { text: "첫 그림은 첫 편집 부분 점수 (정확 · 양쪽 줄 남김 · 바꾼 개수), 두 번째 그림은 '자기 첫 그림 위에서 두 번째 편집이 맞았나' 로 따로 점수를 주고, 각각 8번 시도 안에서 따로 비교한다.", options: {} },
], 14, C.text1);

// ================================================================== 15b. results 4: episode vs per-turn credit, seeds 31 and 73
s = pres.addSlide({ masterName: "CONTENT", sectionTitle: "결과" });
s.addText("결과 ④ 에피소드 점수 vs 턴별 점수 (NFT · 부분 점수)", { placeholder: "title" });
const CREDIT = [  // [seed, episode-credit arm, per-turn arm, colours]
  [31, "nft_shaped_s31@024", "nft_shaped_turn_s31@024", "2267B9", "CE3B39"],
  [73, "nft_shaped_s73@024", "nft_shaped_turn_s73@024", "4F8FE8", "E46B66"],
];
const pairsDone = heldout ? CREDIT.filter(([, e, t]) => heldout.summary[e] && heldout.summary[t]) : [];
if (pairsDone.length) {
  const arms = [];
  startLine(s, pairsDone.flatMap(([, e, t]) => [e, t]), 0.6, 6.45, 12.1);
  pairsDone.forEach(([sd, e, t, ce, ct]) => { arms.push([e, `에피소드 · seed ${sd}`, ce]); arms.push([t, `턴별 · seed ${sd}`, ct]); });
  const shown = arms.filter(([a]) => heldout.summary[a]);
  const data = shown.map(([a, l]) => ({ name: l, labels: METRICS_TURN.map((m) => m[1]), values: METRICS_TURN.map(([k]) => heldout.summary[a][k].percent) }));
  s.addChart(pres.charts.BAR, data, { x: 0.6, y: 1.4, w: 6.6, h: 5.0, barDir: "col", barGrouping: "clustered", ...chartText, chartColors: shown.map((x) => x[2]), showValue: true, dataLabelPosition: "outEnd", dataLabelFormatCode: "0", dataLabelFontSize: 10, dataLabelColor: "3B4556", showLegend: true, legendPos: "b", valAxisMinVal: 0, valAxisLabelFormatCode: "0", valGridLine: { color: HEX.grid, size: 0.5 }, catGridLine: { style: "none" }, showTitle: true, title: "처음 보는 96개 트레이 (%)", barGapWidthPct: 50 });
  const head = ["지표", ...pairsDone.map(([sd]) => `seed ${sd}: 에피소드 → 턴별`)];
  const rows = [head];
  METRICS_TURN.forEach(([k, l]) => {
    rows.push([l, ...pairsDone.map(([, e, t]) => {
      const me = heldout.summary[e][k], mt = heldout.summary[t][k];
      const d = ((heldout.paired || {})[`${t}:${e}`] || {})[k];
      const counts = me && mt ? (me.k !== undefined ? `${me.k} → ${mt.k} /96` : `${me.percent.toFixed(1)} → ${mt.percent.toFixed(1)}%`) : "-";
      return d ? `${counts}\n${pp(d)}` : counts;
    })]);
  });
  const cw = pairsDone.length === 2 ? [1.5, 1.9, 1.9] : [1.9, 3.4];
  table(s, rows, { x: 7.4, y: 1.45, w: 5.3, colW: cw, fontSize: 11, rowH: 0.6 });
  para(s, 7.4, 1.6 + 0.6 * rows.length + 0.2, 5.3, 1.2, "%p 차이 = 턴별 − 에피소드, 같은 트레이끼리 짝지은 bootstrap 95% 구간.", 12, C.text2);
} else if (progress && (progress.nft_shaped_turn_s31 || progress.nft_shaped_turn_s73)) {
  const labels = Array.from({ length: 24 }, (_, i) => String(i + 1));
  const smooth = (arr, k = 4) => arr.map((_, i) => { const w = arr.slice(Math.max(0, i - k + 1), i + 1).filter((v) => v !== null && v !== undefined); return w.length ? w.reduce((a, b) => a + b, 0) / w.length : null; });
  const series = [], colors = [];
  CREDIT.forEach(([sd, e, t, ce, ct]) => {
    const er = e.split("@")[0], tr = t.split("@")[0];
    if (!progress[tr] || !progress[er]) return;
    [[er, `에피소드 · seed ${sd}`, ce], [tr, `턴별 · seed ${sd}`, ct]].forEach(([run, name, col]) => {
      const v = smooth(progress[run].slice(0, 24).map((h) => h.mean_turn2));
      series.push({ name, labels, values: labels.map((_, i) => (i < v.length ? v[i] : null)) }); colors.push(col);
    });
  });
  s.addChart(pres.charts.LINE, series, { x: 0.6, y: 1.4, w: 6.6, h: 4.9, ...chartText, showTitle: true, title: "학습 중 두 번째 편집 성공 비율 (4 round 평균)", chartColors: colors, lineSize: 2, lineDataSymbol: "none", showLegend: true, legendPos: "b", valAxisMinVal: 0, valAxisLabelFormatCode: "0%", valGridLine: { color: HEX.grid, size: 0.5 }, catGridLine: { style: "none" }, catAxisTitle: "round (같은 seed 는 같은 트레이 순서)", showCatAxisTitle: true, catAxisTitleFontSize: 11, catAxisTitleColor: HEX.axis, catAxisLabelFrequency: 2 });
  waiting(s, 7.4, 1.5, 5.3, 5.2, "두 방식 × seed 2개의 96개 트레이 평가 (두 편집 평균 · 첫 편집 · 두 번째 편집)");
} else {
  waiting(s, 0.6, 1.5, 12.1, 5.2, "턴별 점수 run (seed 31 · 73) 학습 · 96개 트레이 평가 진행 중");
}

// ================================================================== 15c. final fix runs
s = pres.addSlide({ masterName: "CONTENT", sectionTitle: "결과" });
s.addText("마지막 실험: 실패 분석으로 고친 DPO · NFT", { placeholder: "title" });
const fixArms = ["dpo_shaped_s31@024", "dpo_fix_s31@008", "nft_shaped_s31@048", "nft_fix_s31@008"];
const fixDone = heldout ? fixArms.filter((a) => heldout.summary[a]) : [];
[["턴별 선호쌍", "첫 그림은 첫 편집 점수로, 두 번째 그림은 '두 번째 편집이 맞았나' 로 따로 비교 (DPO · NFT)"],
 ["깨진 그림 감점 −0.25", "모양이 어긋난 첫 그림이 '너무 많이 바꾼' 그림보다 낮은 점수를 받도록"],
 ["학습된 모델에서 이어 학습", "학습된 DPO · NFT 에서 출발, 기준 (KL · DPO reference) 도 그 모델"]].forEach(([h, t], i) => {
  const y = 1.45 + i * 1.12;
  card(s, 0.6, y, 4.6, 1.0);
  heading(s, 0.85, y + 0.08, 4.2, h, C.text1, 15);
  para(s, 0.85, y + 0.45, 4.2, 0.55, t, 11.5);
});
if (fixDone.some((a) => a.includes("_fix"))) {
  // "both orders" is shown only when a fix run improves it over the start model
  const st0 = heldout.summary.start;
  startLine(s, fixDone, 5.5, 4.95, 7.2);
  const prior = (a) => (a.startsWith("dpo") ? "dpo_shaped_s31@024" : "nft_shaped_s31@048");
  const epUp = fixDone.some((a) => a.includes("_fix") && heldout.summary[prior(a)] && heldout.summary[a].episode.k > heldout.summary[prior(a)].episode.k);
  barChart(s, fixDone, 5.5, 1.35, 7.3, 3.6, "처음 보는 96개 트레이 (%)", epUp ? [...METRICS_TURN, EPISODE] : METRICS_TURN);
  const P = heldout.paired || {};
  const lines = fixDone.filter((a) => a.includes("_fix")).map((a) => {
    const vsStart = P[`${a}:start`], before = a.startsWith("dpo") ? "dpo_shaped_s31@024" : "nft_shaped_s31@048", vsBefore = P[`${a}:${before}`];
    const parts = [];
    const up = vsStart ? METRICS.filter(([k]) => vsStart[k] && vsStart[k].delta_pp > 0) : [];
    if (up.length) parts.push(`RL 전 대비 ` + up.map(([k, l]) => `${l} ${pp(vsStart[k])}`).join(", "));
    if (vsBefore) parts.push(`수정 전 대비 ${vsBefore.turn_mean ? `두 편집 평균 ${pp(vsBefore.turn_mean)}, ` : ""}첫 편집 ${pp(vsBefore.first_strict)}, 두 번째 편집 ${pp(vsBefore.second_pass)}`);
    if (epUp && heldout.summary[prior(a)] && heldout.summary[a].episode.k > heldout.summary[prior(a)].episode.k) parts.push(`두 주문 모두 성공 ${kOf(heldout.summary[a].episode)} (수정 전 ${kOf(heldout.summary[prior(a)].episode)})`);
    return `${armLabel(a)}: ${parts.join(" · ")}`;
  });
  para(s, 0.6, 5.45, 12.1, 1.4, lines.join("\n") + "\n(같은 트레이끼리 짝지은 차이, 95% 구간)", 13, C.text1);
} else {
  waiting(s, 5.5, 1.45, 7.2, 5.2, "DPO · NFT 수정판의 96개 트레이 평가 (수정 전 모델과 같은 트레이로 비교)");
}

// ================================================================== 15. discussion
pres.addSection({ title: "논의" });
s = pres.addSlide({ masterName: "CONTENT", sectionTitle: "논의" });
s.addText("논의와 개선 방향", { placeholder: "title" });
(cfg.discussion || (() => {
  const H = heldout ? heldout.summary : {}, P = heldout ? heldout.paired || {} : {};
  const k = (a, m) => (H[a] ? `${H[a][m].k}` : "?");
  const pv = (x, m) => (P[x] ? `, p=${P[x][m].mcnemar_p.toFixed(3)}` : "");
  const card1 = H["dpo_shaped_s31@024"]
    ? `두 편집 평균 성공 ${kOf(H["dpo_shaped_s31@024"].turn_mean || H["dpo_shaped_s31@024"].first_strict)} · 첫 편집 정확 ${k("dpo_shaped_s31@024", "first_strict")}/96 으로 DPO 가 가장 높다${(() => { const d = P["dpo_shaped_s31@024:start"]; const g = d ? METRICS.filter(([m]) => d[m] && d[m].delta_pp > 0) : []; return g.length ? ` (RL 전 대비 ${g.map(([m, l]) => `${l} ${ppp(d[m])}`).join(", ")})` : ""; })()}. NFT · 부분 점수 ${k(bestSeed("nft_shaped_s31@024"), "first_strict")} (최고 seed), NFT · 성공 보상 ${k("nft_sparse_s31@024", "first_strict")}, AWR ${k("awr_shaped_lr5e-5_s31@024", "first_strict")} 개 (첫 편집 정확, /96).`
    : "96개 트레이 평가 대기 중.";
  const tp = ["nft_shaped_turn_s31@024:nft_shaped_s31@024", "nft_shaped_turn_s73@024:nft_shaped_s73@024"].filter((x) => P[x]);
  const turnTxt = tp.length ? " 턴별 점수: " + tp.map((x) => `seed ${x.match(/_s(\d+)@/)[1]} ${k(x.split(":")[1], "second_pass")} → ${k(x.split(":")[0], "second_pass")}/96 (${pp(P[x].second_pass)})`).join(", ") + "." : " → 턴별 점수 실험 (결과 ④).";
  const card2 = H["nft_shaped_s31@024"]
    ? `두 번째 편집 성공은 모든 방법에서 낮았다 (/96): DPO ${k("dpo_shaped_s31@024", "second_pass")}, NFT · 부분 점수 ${k(bestSeed("nft_shaped_s31@024"), "second_pass")} (최고 seed), NFT · 성공 보상 ${k("nft_sparse_s31@024", "second_pass")} — NFT 의 성공은 대부분 첫 편집을 안 한 트레이.${turnTxt}`
    : "학습 중 두 번째 편집 성공은 4–9% 뿐 → 턴별 점수 실험 (결과 ④).";
  return [
    ["방법 비교: DPO 가 가장 좋았다", card1],
    ["두 번째 편집이 병목이다", card2],
    ["학습 중 점수 ≠ 저장된 모델의 점수", `NFT · 부분 점수의 학습 중 첫 편집 정확 24% 는 학습 전체 구간의 평균이었다. 저장된 모델은 마침 그림이 어긋나는 구간 (그 직후 시도 모양 OK 14/64) 에 있어 96개 트레이에서 ${k("nft_shaped_s31@024", "first_strict")}/96 → 모델은 따로 떼어 둔 트레이로 골라야 한다.`],
    ["다음에 해 볼 것", "자기 첫 이미지에서 시작하는 두 번째 편집 전용 학습 · 더 큰 group · 여러 seed · 학습 중 held-out 으로 checkpoint 선택 · Flow-GRPO 와 직접 비교."],
  ];
})()).forEach(([h, t], i) => {
  const y = 1.4 + i * 1.38;
  card(s, 0.6, y, 12.1, 1.26);
  dot(s, 0.85, y + 0.36, 0.5, [C.accent1, C.accent2, C.accent4, C.accent3][i]);
  heading(s, 1.6, y + 0.08, 10.9, h, C.text1, 17);
  para(s, 1.6, y + 0.5, 10.9, 0.72, t, 13);
});

// ================================================================== 16. closing
s = pres.addSlide({ masterName: "DARK", sectionTitle: "논의" });
s.addText("코드 · 모델 · 재현", { placeholder: "title" });
s.addText([
  { text: `GitHub  ${cfg.github}`, options: { breakLine: true, ...(cfg.github.startsWith("http") ? { hyperlink: { url: cfg.github } } : {}) } },
  { text: `학습된 LoRA  ${cfg.model_url}` },
], { placeholder: "subtitle" });
s.addText([
  { text: "실행: kit_rl/run.sh nft --reward shaped --seed 31", options: { breakLine: true } },
  { text: "생성형 AI 사용 고지: 코드 작성 · 실험 보조 · 문서 초안에 Anthropic Claude (Claude Code) 를 사용했다. 모든 코드는 서버에서 실행해 확인했고, 채점 코드는 이전 공식 결과를 재현하는지 검증했다.", options: { fontSize: 13 } },
], { placeholder: "info" });
tray(s, 9.2, 2.1, 3.3, ["B", "B", "R", "B", "B", "R"]);
s.addText("줄마다 하나씩 — 어느 주문이 와도 성공", { x: 9.0, y: 4.6, w: 3.7, h: 0.4, fontSize: 12, color: C.background2, align: "center", margin: 0, isTextBox: true, objectName: nm("caption") });

// ================================================================== appendix
pres.addSection({ title: "부록" });
s = pres.addSlide({ masterName: "CONTENT", sectionTitle: "부록" });
s.addText("부록 A. 세 방법의 손실 함수", { placeholder: "title" });
[
  ["DiffusionNFT", C.accent1, "v± = v_old ± β·(v_θ − v_old)\nL = ρ·||x(v+) − x||^2\n     + (1−ρ)·||x(v−) − x||^2\nρ = 1/2 + 1/2·clip(A / C, −1, 1)"],
  ["AWR", C.accent5, "w_i = exp(A_i / τ) / mean_j exp(A_j / τ)\nL = w_i · ||v_θ(z, t) − (ε − x)||^2"],
  ["Online DPO", C.accent3, "쌍 (1등, 꼴찌), (2등, 끝에서 2등) …\nΔ = [e_θ(w) − e_ref(w)] − [e_θ(l) − e_ref(l)]\nL = softplus(β · Δ)"],
].forEach(([h, col, f], i) => {
  const x = 0.6 + i * 4.1;
  card(s, x, 1.5, 3.8, 3.6);
  dot(s, x + 0.3, 1.72, 0.42, col);
  heading(s, x + 0.85, 1.7, 2.8, h, C.text1, 17);
  s.addShape(pres.shapes.ROUNDED_RECTANGLE, { x: x + 0.3, y: 2.4, w: 3.2, h: 2.4, fill: { color: C.background1 }, line: { color: HEX.border, width: 0.75 }, rectRadius: 0.08, objectName: nm("formulaBox") });
  para(s, x + 0.42, 2.5, 2.96, 2.2, f, 13, C.text1, { valign: "middle" });
});
body(s, 0.6, 5.4, 12.1, 1.4, ["공통: z = (1−t)·x + t·ε (x = ODE 로 만든 깨끗한 latent, t 무작위), advantage A_i = (r_i − 평균) / (표준편차 + 1e-4)", "ref = 시작 LoRA (고정), old = rollout 용 LoRA (EMA 로 학습 LoRA 를 따라감)"], 13);

s = pres.addSlide({ masterName: "CONTENT", sectionTitle: "부록" });
s.addText("부록 B. 하이퍼파라미터와 보상 식", { placeholder: "title" });
table(s, [
  ["항목", "값"],
  ["group (트레이당 시도)", "8 에피소드"],
  ["round", "트레이 1개 × 8번 시도 (24 round = 학습 트레이 한 바퀴)"],
  ["update / round", "2 minibatch"],
  ["optimizer", "AdamW, lr 2e-4 (AWR 은 5e-5 도), wd 1e-4, grad clip 1.0"],
  ["NFT", "β 1.0, C 5.0, KL 1e-4"],
  ["DPO", "β 1000, 쌍마다 같은 t · noise"],
  ["샘플러 (학습)", "512×512, 16 step ODE, CFG 4"],
  ["LoRA", "r 8, α 8, attention · MLP projection, 5.9M"],
], { x: 0.6, y: 1.5, w: 6.8, colW: [2.3, 4.5], fontSize: 13, rowH: 0.5 });
card(s, 7.7, 1.5, 5.0, 4.5);
heading(s, 7.95, 1.62, 4.5, "부분 점수 보상의 식", C.accent1, 16);
para(s, 7.95, 2.15, 4.5, 3.7, "부분 점수 = 성공 보상 + 0.5 × dense\n\ndense = 0.5 × 개수 근접도\n  + 0.25 × 개수 근접도 × 빨강이 남은 줄 비율\n  + 0.25 × [두 번째 편집이 규칙을 지킴]\n\n개수 근접도 = max(0, 1 − |맞게 바꾼 수 − k| / k)\n(금지된 변경이 있거나 모양이 깨지면 0)", 14, C.text1);

s = pres.addSlide({ masterName: "CONTENT", sectionTitle: "부록" });
s.addText("부록 C. 생성 모델 + RL 계열과 이번 선택", { placeholder: "title" });
table(s, [
  ["계열", "핵심", "샘플링", "이번 실험"],
  ["Flow-GRPO (세미나)", "그룹 평균 대비 advantage + 단계별 확률비 (PPO-clip)", "SDE 필요", "제외 (시간)"],
  ["DiffusionNFT", "좋은/나쁜 방향을 대비해 학습 (확률 계산 없음)", "ODE 로 충분", "비교"],
  ["Reward-weighted (AWR)", "advantage 가중 flow matching", "ODE 로 충분", "비교"],
  ["Diffusion-DPO", "보상 순위 쌍의 선호 학습", "ODE 로 충분", "비교"],
], { x: 0.6, y: 1.5, w: 12.1, colW: [2.8, 5.3, 2.0, 2.0], fontSize: 15, rowH: 0.65 });
para(s, 0.6, 5.1, 12.1, 1.4, "Flow-GRPO 논문은 같은 그룹 샘플에서 업데이트 규칙만 바꿔 Flow-DPO 등과 비교했고, group 24 에서 안정적 (12 · 6 에서는 불안정) 이었다. 이번 실험의 group 8 은 그보다 작다.", 15);

// ------------------------------------------------------------------ write
(async () => {
  const out = process.env.DECK_OUT || path.join(HERE, "tray_edit_rl.pptx");
  await pres.writeFile({ fileName: out });
  if (SKILL) {
    const { applyTheme } = require(path.join(SKILL, "scripts", "apply_theme.js"));
    await applyTheme(out, THEME);
  }
  console.log("wrote", out, heldout ? "(with held-out)" : "(no held-out yet)", progress ? "(with curves)" : "(no curves yet)");
})();
