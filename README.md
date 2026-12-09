# 보상만으로 배우는 2턴 트레이 편집 — 확산 이미지 편집 모델의 RL 방법 비교

강화학습개론 (2026-2) 기말 프로젝트 · 1인 팀 · 20210354 김상협

**발표 자료**: [PDF 로 보기](slides/tray_edit_rl.pdf) · [PPTX 다운로드](slides/tray_edit_rl.pptx)

> **상태 (2026-12-09 18:00 KST)**: 방법 비교 4개 run (24 round) 학습 완료·진행 중, NFT 연장 (72 round) 과 seed 73 학습 및 held-out 평가 진행 중. `결과` 절의 빈칸은 평가가 끝나면 채운다.

## 1. 한 줄 요약

시연 데이터 없이 **검증기 보상만으로** 이미지 편집 모델(FLUX.2-klein-base-4B + LoRA)을 학습해,
첫 편집에서 *다음 주문을 대비하는* 선택을 하도록 만드는 문제를 풀고, 세 가지 확산 모델용 RL 알고리즘
(DiffusionNFT, Advantage-Weighted flow matching, Online Diffusion-DPO)과 두 가지 보상 설계(sparse / shaped)를 비교한다.

## 2. 관심 계기

- 연구실에서 flow·diffusion 생성 모델을 다루다가, 강화학습 수업을 들으며 생성 모델과 RL 의 결합을 고민하게 되었다.
- diffusion policy 등 여러 방향 중 가장 궁금했던 것은 Flow-GRPO 같은 방법이었고, 이를 세미나에서 발표했다
  ([세미나 발표 자료](https://docs.google.com/presentation/d/17nxJO0Srcoc5x5LV3goN_o2FgO0Pm0bhfTVLPQrLDUs/edit?usp=drive_link)).
  핵심은 "점수는 매길 수 있지만 미분은 할 수 없는 보상" (개수·철자 검사는 계단 함수라 ∂r/∂x = 0) 을
  그룹 상대 advantage 로 최적화한다는 점이다.
- 더 찾아보니 DiffusionNFT, reward-weighted regression, Diffusion-DPO 등 다양한 diffusion + RL 학습 과정이 있었다.
- 시간 제약 때문에 큰 프로젝트나 연구 주제 (world model) 에 붙이기보다, 기존 flow 편집 모델이 지시를 더 올바르게
  따르도록 바꾸는 방법을 간단한 실험 세팅에서 직접 구현·비교했다.
- Flow-GRPO 는 step 별 log-prob 을 위해 SDE rollout 이 필요해 4B 모델·2턴·그룹 8 설정에서는 마감 안에 돌리기 어려웠다.
  그래서 ODE rollout 만으로 학습할 수 있는 세 방법을 골랐고, Flow-GRPO 논문처럼 **같은 rollout 에서 업데이트 규칙만 바꿔** 비교한다.

## 3. 문제와 목표

2행 3열 트레이에 말 6개가 놓여 있다. 같은 색(donor, 예: 빨강) 말 4개 중 2개 (또는 5개 중 3개)를
다른 색(receiver, 예: 파랑)으로 바꾸라는 **첫 주문**을 받는다. 첫 주문은 "다음에 위 줄 또는 아래 줄에서
하나를 더 바꾸라는 주문이 같은 확률로 온다"고만 알려 주고, 어느 줄인지는 첫 편집이 끝난 뒤
**두 번째 주문**에서 공개한다.

- 첫 편집이 donor 말을 **양쪽 줄에 하나씩** 남기면 두 번째 주문이 어느 줄로 오든 성공할 수 있다.
- 한쪽 줄을 비우면 50% 확률로 두 번째 주문이 불가능해진다.
- 두 번째 편집은 모델이 **스스로 만든 첫 이미지**를 입력으로 받는다 (시연 이미지가 아님).

좋은 첫 편집인지는 두 번째 턴이 끝나야 드러나므로 (지연 보상, credit assignment), 정답 이미지를
따라 그리는 학습보다 에피소드 보상을 직접 최대화하는 RL 이 맞는 문제다.

**목표**: 시연 없이 RL 만으로 held-out 96개 트레이에서 (1) 첫 편집 정확도, (2) 첫 편집 정확 + 양쪽 줄 확보,
(3) 두 주문 모두 성공 비율을 시작 모델보다 높이고, 어떤 RL 방법이 가장 효과적인지 찾는다.

## 4. 환경과 데이터

| 항목 | 내용 |
|---|---|
| 트레이 생성 | 512×512 렌더링, 2×3 칸, 6색 (빨강·파랑·초록·노랑 등) 중 donor→receiver 방향 6가지 |
| 조합 | 색 방향 6 × 첫 주문 개수 2 (4개 중 2 / 5개 중 3) × 두 번째 주문 줄 2 = 24 조합, 두 분할에 균형 배치 |
| 학습 분할 | 트레이 24개 (RL 은 이미지와 지시문만 사용; 시연 이미지는 사용하지 않음) |
| 평가 분할 | 별도 트레이 96개 (모두 "양쪽 줄 확보" 편집과 "한쪽 줄 비우기" 편집이 둘 다 합법) |
| 전처리 | 지시문 텍스트 임베딩을 미리 계산해 캐시 (`text.pt`), 원본 이미지를 VAE latent 로 인코딩해 캐시 |
| 검증기 | 칸별 색을 CIELab 거리로 판정하고 모양·위치·트레이 보존(geometry)을 검사 (`score.py`, `twoturn/score_episode.py`) |

## 5. MDP 설계

| 요소 | 정의 |
|---|---|
| 상태 s₁ | 원본 트레이 이미지 + 첫 지시문 |
| 행동 a₁ | 편집 모델이 생성한 첫 편집 이미지 (16-step flow ODE 로 샘플링한 latent) |
| 상태 s₂ | **모델 자신의** 첫 편집 이미지 + 두 번째 지시문 (줄은 이때 공개, 위/아래 1/2 확률) |
| 행동 a₂ | 두 번째 편집 이미지 |
| 보상 (sparse, 과제 보상) | 0.25·[첫 편집 정확] + 0.25·[첫 편집 정확 ∧ 양쪽 줄에 donor 남음] + 0.5·[두 주문 모두 정확] |
| 보상 (shaped) | sparse + 0.5·dense. dense = 0.5·개수 근접도 + 0.25·개수 근접도×(donor 가 남은 줄 비율) + 0.25·[두 번째 편집 합법] |

개수 근접도 = max(0, 1 − |올바르게 바꾼 말 수 − k| / k) (금지된 변경이 있거나 모양이 깨지면 0).
시작 모델은 초기 rollout 의 대부분에서 sparse 보상 0을 받는다 (기존 run 초반 3 round: 12개 중 0–1개).
그래서 group 안 보상이 모두 같아 학습 신호가 없는 문제를 줄이려고 shaped 보상을 비교군에 넣었다.
**모델 선택과 최종 평가는 sparse 보상(과제 지표)만 사용**해 부분 점수가 결과를 부풀리지 않게 했다.

## 6. 정책과 RL 알고리즘

- **정책**: FLUX.2-klein-base-4B (고정) + LoRA (r=8, α=8, attention/MLP projection, 학습 파라미터 5.9M).
  시작점은 단일 편집 예시로 128 step 학습한 공통 warm-start LoRA (2턴 과제 시연은 본 적 없음).
- **rollout**: 트레이 하나당 G=8개 2턴 에피소드. 첫 편집 8장 → 각 첫 이미지를 PNG 로 저장·재로딩 →
  두 번째 편집. 16 step flow-matching ODE, CFG 4.
- **어댑터 3개**: `default`(학습), `old`(rollout 용, EMA 로 따라감), `ref`(시작점 고정, KL/DPO 기준).
- **advantage**: Aᵢ = (rᵢ − mean(r)) / (std(r) + 1e-4), 그룹 안 보상이 모두 같으면 update 생략.

| 방법 | 손실 (한 샘플, 무작위 t 에서 z = (1−t)x + tε) |
|---|---|
| **DiffusionNFT** | v_± = v_old ± β(v_θ − v_old); L = (C/β)·[ρ·‖x̂(v₊) − x‖² + (1−ρ)·‖x̂(v₋) − x‖²] + λ_KL‖v_θ − v_ref‖², ρ = ½ + ½·clip(A/C, −1, 1) |
| **AWR (advantage-weighted FM)** | L = wᵢ·‖v_θ(z, t) − (ε − x)‖², wᵢ = exp(Aᵢ/τ) / mean(exp(A/τ)), τ = 1 |
| **Online Diffusion-DPO** | 보상 순위로 (1등, 꼴찌), (2등, 끝에서 2등)… 쌍; Δ = (e_θ(w) − e_ref(w)) − (e_θ(l) − e_ref(l)), L = softplus(β_DPO·Δ), e = 흐름 정합 오차 |

### 하이퍼파라미터

| 항목 | 값 |
|---|---|
| group size G | 8 에피소드 / 트레이 |
| round 수 | 24 (학습 트레이 24개 × 1 epoch, 시드별 고정 순서) |
| update / round | 2 minibatch (턴 × 샘플 단위를 섞어 반으로 나눔) |
| optimizer | AdamW, lr 2e-4 (AWR 은 5e-5 추가), weight decay 1e-4, grad clip 1.0 |
| NFT | β = 1.0, C (adv clip) = 5.0, λ_KL = 1e-4 |
| DPO | β_DPO = 1000, 쌍당 같은 t·noise 공유 |
| 샘플러 | 512×512, 16 step ODE, CFG 4 |

## 7. 실험 설계와 평가

| run | 알고리즘 | 보상 | 비교 목적 |
|---|---|---|---|
| `nft_sparse_s31` | DiffusionNFT | sparse | 기준 |
| `nft_shaped_s31` | DiffusionNFT | shaped | 보상 설계 효과 |
| `awr_shaped_s31` | AWR | shaped | 알고리즘 비교 |
| `dpo_shaped_s31` | Online DPO | shaped | 알고리즘 비교 |
| `awr_shaped_lr5e-5_s31` | AWR (lr 5e-5) | shaped | 학습률 비교 — lr 2e-4 AWR 이 색을 망가뜨려 보상 0 에 갇힌 뒤 추가 |
| `nft_shaped_s31` 연장 | DiffusionNFT | shaped | 학습량 비교 — 24 round 뒤 같은 run 을 72 round (학습 트레이 3바퀴) 까지 이어 학습, 24·48·72 round 모델을 각각 평가 |
| `nft_shaped_s73` | DiffusionNFT | shaped | 시드 변동 — 같은 설정을 seed 73 으로 48 round |
| `nft_shaped_turn_s31` | DiffusionNFT | shaped, **턴별 점수** | 신용 할당 — 첫 편집은 첫 편집 점수(정확·양쪽 줄·부분 점수)로, 두 번째 편집은 자기 첫 이미지 위에서 맞게 고쳤는지로 따로 advantage. 같은 seed 라 학습 트레이 순서가 `nft_shaped_s31` 과 같아 round 별로 바로 비교된다 |
| `nft_shaped_turn_s73` | DiffusionNFT | shaped, **턴별 점수** | 같은 비교를 seed 73 으로 반복 (`nft_shaped_s73` 의 24 round 모델과 짝) — 에피소드 점수 vs 턴별 점수 × seed 2개 |
| `dpo_fix_s31` | Online DPO | shaped, **턴별 선호쌍 + 깨진 그림 감점 0.25** | 실패 분석 후 마지막 수정 실험: `dpo_shaped_s31@024` 에서 이어 8 round (`--init_from dpo_shaped_s31@024 --credit turn --broken_penalty 0.25 --max_rounds 8`) |
| `nft_fix_s31` | DiffusionNFT | shaped, **턴별 점수 + 깨진 그림 감점 0.25** | 같은 수정, `nft_shaped_s31@048` 에서 이어 8 round |

- **선택 규칙**: 학습 rollout 의 sparse 보상 곡선 (후반 절반 평균)으로 최고 방법을 고른다. held-out 평가는 선택에 쓰지 않는다.
- **평가**: held-out 96 트레이, 턴당 한 장 (재시도·선택 없음), 512×512, 20 step, CFG 4, 트레이별 고정 noise seed.
- **지표**: first_strict, first_and_both, episode (각각 96 중 성공 수), 그리고 실패 원인 분석용으로
  second_pass (두 번째 편집이 자기 첫 이미지 위에서 맞는가), episode_given_setup (첫 편집이 양쪽 줄을 남긴 트레이 중 두 주문 모두 성공한 비율).
- **불확실성**: 비율은 Wilson 95% 구간, 같은 트레이끼리의 차이는 paired bootstrap 95% 구간 (20,000회) + exact McNemar p.
- **시드 변동**: 학습 중 점수가 가장 높았던 NFT·shaped 를 seed 73 으로 반복 (24·48 round 모두 평가).
- **이어 학습**: `--epochs` 만 늘려 같은 명령을 다시 실행하면 저장된 상태 (LoRA·optimizer·기록) 에서 이어 간다. 매 epoch 끝의 모델은 `checkpoints/roundNNN/` 에 남는다.

## 8. 결과

<!-- results:start -->

처음 보는 96개 트레이, 모델마다 턴당 1장 (괄호: 95% 구간, % — 개수 지표는 Wilson, 두 편집 평균은 트레이 bootstrap).

두 편집 평균 성공 = 트레이마다 (첫 편집 정확 + 두 번째 편집 성공) / 2 의 평균 (`kit_rl/results/derive.py`). 구성 지표도 같은 표에 둔다.

| 모델 | 두 편집 평균 성공 | 첫 편집 정확 | 양쪽 줄 남김 | 두 번째 편집 성공 | 두 주문 모두 성공 | 준비 후 성공률 |
|---|---|---|---|---|---|---|
| 시작 모델 (RL 전) | 8.3% [4.7, 13.0] | 8/96 [4.3, 15.6] | 7/96 [3.6, 14.3] | 8/96 [4.3, 15.6] | 2/96 [0.6, 7.3] | 1/7 |
| NFT · 성공 보상, 24 round | 5.7% [2.6, 8.8] | 2/96 [0.6, 7.3] | 2/96 [0.6, 7.3] | 9/96 [5.0, 16.9] | 0/96 [0.0, 3.9] | 0/2 |
| NFT · 부분 점수, 24 round | 3.1% [1.0, 5.7] | 6/96 [2.9, 13.0] | 2/96 [0.6, 7.3] | 0/96 [0.0, 3.9] | 0/96 [0.0, 3.9] | 0/2 |
| DPO · 부분 점수, 24 round | 14.1% [9.9, 18.8] | 25/96 [18.3, 35.6] | 12/96 [7.3, 20.6] | 2/96 [0.6, 7.3] | 0/96 [0.0, 3.9] | 0/12 |
| AWR · 부분 점수 (lr 5e-5), 24 round | 0.0% [0.0, 0.0] | 0/96 [0.0, 3.9] | 0/96 [0.0, 3.9] | 0/96 [0.0, 3.9] | 0/96 [0.0, 3.9] | 0/0 |
| NFT · 부분 점수 seed 73, 24 round | 6.8% [3.1, 10.9] | 5/96 [2.2, 11.6] | 3/96 [1.1, 8.8] | 8/96 [4.3, 15.6] | 1/96 [0.2, 5.7] | 1/3 |

준비 후 성공률 = 첫 편집이 양쪽 줄에 donor 를 남긴 트레이 중 두 주문 모두 성공한 수.

같은 트레이끼리 짝지은 차이 (%p, paired bootstrap 95% 구간, McNemar p):

| 비교 | 두 편집 평균 성공 | 첫 편집 정확 | 양쪽 줄 남김 | 두 번째 편집 성공 | 두 주문 모두 성공 |
|---|---|---|---|---|---|
| AWR · 부분 점수 (lr 5e-5), 24 round − 시작 모델 (RL 전) | -8.3 [-13.0, -4.2] p=0.000 | -8.3 [-14.6, -3.1] p=0.008 | -7.3 [-12.5, -2.1] p=0.016 | -8.3 [-14.6, -3.1] p=0.008 | -2.1 [-5.2, 0.0] p=0.500 |
| DPO · 부분 점수, 24 round − 시작 모델 (RL 전) | +5.7 [0.0, 11.5] p=0.079 | +17.7 [7.3, 28.1] p=0.002 | +5.2 [-3.1, 13.5] p=0.332 | -6.2 [-12.5, -1.0] p=0.070 | -2.1 [-5.2, 0.0] p=0.500 |
| NFT · 부분 점수, 24 round − 시작 모델 (RL 전) | -5.2 [-9.9, -0.5] p=0.051 | -2.1 [-9.4, 5.2] p=0.774 | -5.2 [-11.5, 1.0] p=0.180 | -8.3 [-14.6, -3.1] p=0.008 | -2.1 [-5.2, 0.0] p=0.500 |
| NFT · 부분 점수 seed 73, 24 round − 시작 모델 (RL 전) | -1.6 [-7.3, 4.2] p=0.725 | -3.1 [-10.4, 4.2] p=0.581 | -4.2 [-10.4, 2.1] p=0.344 | +0.0 [-7.3, 7.3] p=1.000 | -1.0 [-4.2, 2.1] p=1.000 |
| NFT · 성공 보상, 24 round − 시작 모델 (RL 전) | -2.6 [-7.8, 2.1] p=0.403 | -6.2 [-12.5, 0.0] p=0.109 | -5.2 [-11.5, 1.0] p=0.180 | +1.0 [-6.2, 8.3] p=1.000 | -2.1 [-5.2, 0.0] p=0.500 |

첫 편집 실패 유형 (트레이 수):

| 모델 | 개수 맞게 바꿈 | 너무 많이 바꿈 | 너무 적게 바꿈 | 토큰·트레이 모양 어긋남 | 첫 편집 정확 |
|---|---|---|---|---|---|
| 시작 모델 (RL 전) | 12 | 80 | 4 | 0 | 8 |
| NFT · 성공 보상, 24 round | 2 | 54 | 40 | 0 | 2 |
| NFT · 부분 점수, 24 round | 30 | 15 | 51 | 84 | 6 |
| DPO · 부분 점수, 24 round | 28 | 54 | 14 | 1 | 25 |
| AWR · 부분 점수 (lr 5e-5), 24 round | 0 | 94 | 2 | 4 | 0 |
| NFT · 부분 점수 seed 73, 24 round | 5 | 2 | 89 | 0 | 5 |

<!-- results:end -->

## 9. 실행 방법

이 코드는 FLUX.2-klein 편집 키트 (`twoturn/`, `main/train/branches.py`, `overnight/train/variants.py`,
`warmstart/run/`) 옆에 `kit_rl/` 폴더를 두고 실행한다. GPU 한 장(24 GB급, 실측 약 12 GB 사용)당 run 하나.

```bash
# 학습 (GPU 하나에 run 하나)
CUDA_VISIBLE_DEVICES=0 kit_rl/run.sh nft --reward sparse --seed 31 --name nft_sparse_s31
CUDA_VISIBLE_DEVICES=1 kit_rl/run.sh nft --reward shaped --seed 31 --name nft_shaped_s31
CUDA_VISIBLE_DEVICES=2 kit_rl/run.sh awr --reward shaped --seed 31 --name awr_shaped_s31
CUDA_VISIBLE_DEVICES=3 kit_rl/run.sh dpo --reward shaped --seed 31 --name dpo_shaped_s31
CUDA_VISIBLE_DEVICES=2 kit_rl/run.sh awr --reward shaped --seed 31 --lr 5e-5 --name awr_shaped_lr5e-5_s31

# 학습량·시드 실험: 끝난 run 은 --epochs 만 늘려 다시 실행하면 이어 학습된다
CUDA_VISIBLE_DEVICES=1 kit_rl/run.sh nft --reward shaped --seed 31 --epochs 3 --name nft_shaped_s31
CUDA_VISIBLE_DEVICES=0 kit_rl/run.sh nft --reward shaped --seed 73 --epochs 2 --name nft_shaped_s73
```

```bash
# 학습 곡선 확인 (sparse 보상 기준)
python kit_rl/progress.py --json kit_rl/results/progress.json
```

```bash
# held-out 생성: arm = start | <run> | <run>@<round>, shard 0-7
CUDA_VISIBLE_DEVICES=3 kit_rl/eval_worker.sh   # (run.sh 와 같은 환경) 한 shard 직접: python kit_rl/evaluate_rl.py nft_shaped_s31@048 0
```

```bash
# 여러 GPU 가 나눠 평가: 대기열에 (우선순위 arm) 쌍을 넣고 GPU 마다 worker 하나
python kit_rl/eval_worker.py --enqueue 10 start 20 nft_shaped_s31@024 30 dpo_shaped_s31@024
for g in 0 1 2 3; do CUDA_VISIBLE_DEVICES=$g nohup kit_rl/eval_worker.sh > kit_rl/logs/eval_gpu$g.log 2>&1 & done
```

```bash
# 채점 + 신뢰구간 + paired 비교
python kit_rl/score_rl.py --arms start nft_shaped_s31@024 dpo_shaped_s31@024 --paired dpo_shaped_s31@024:start --out kit_rl/results/heldout.json
```

- 학습 중 `kit_rl/runs/<name>/STOP` 파일을 만들면 현재 round 뒤 종료하고 adapter 를 저장한다.
- 중단된 run 은 같은 명령으로 다시 실행하면 `training_state.pt` 에서 이어서 학습한다.
- run 폴더: `config.json`, `history.json` (round 별 보상), `rollouts/` (모든 rollout 이미지와 채점), `pytorch_lora_weights.safetensors`, `complete.json`, `checkpoints/roundNNN/` (epoch 마다의 모델).
- worker 는 아직 없는 checkpoint 의 job 은 건너뛰고 기다리므로, 학습이 끝나기 전에 대기열을 미리 넣어 둘 수 있다.

## 10. 학습된 모델

- 다운로드: [링크 — 업로드 후 기입]
- 파일: `pytorch_lora_weights.safetensors` (LoRA, 약 24 MB). 베이스 모델 FLUX.2-klein-base-4B 와 함께 로드.

## 11. 저장소 구조

```
kit_rl/
  train_rl.py      # 2턴 rollout 수집 + NFT / AWR / DPO 업데이트 + 보상 (sparse/shaped)
  run.sh           # 서버 환경 변수 설정 후 train_rl.py 실행
  progress.py      # run 별 학습 보상 곡선 요약
  evaluate_rl.py   # held-out 96 트레이 생성 (기존 평가 프로토콜 재사용, run@round 지정 가능)
  eval_worker.py   # GPU 여러 장이 나눠 쓰는 평가 대기열 (eval_worker.sh 로 실행)
  score_rl.py      # 검증기 채점, Wilson CI, paired bootstrap, McNemar
  results/         # 요약 JSON (기준선, 학습 곡선, held-out 결과)
slides/            # 발표 자료: build.js (결과 JSON → PPT), render.sh (검증·PDF), tray_edit_rl.pptx / .pdf
```

## 12. 한계

- 학습 트레이 24개, round 24개로 작은 규모이고 시드 수가 적다 (주 비교는 시드 31 한 개, 최고 방법만 시드 73 추가).
- 학습 곡선 기반 선택은 rollout noise 에 민감하다.
- 검증기 점검 (`score.py`): 원본 120장 (학습 24 + 평가 96) 을 그대로 넣으면 120/120 원래 색을 정확히 읽는다. 다만 색 판정은 느슨하고 (트레이의 두 색 중 가까운 쪽, 색상 ±32° 허용: 청록→초록, 파랑→보라로 읽음) 모양 판정은 엄격하다 (토큰 면적 ±50%, 중심 이동 반지름 30% 이내, 트레이 테두리·배경 밝기). NFT 24 round 에서 색·개수는 맞았는데 모양 검사만으로 떨어진 트레이는 12개다.
- 보상 설계: 너무 많이 바꾼 그림과 모양이 어긋난 그림이 같은 0점이고, 1개만 바꿔도 부분 점수를 받는다 (수정판에서 깨진 그림 감점 추가).
- 2턴째 DPO 선호쌍은 서로 다른 첫 그림 위에서 만든 두 번째 그림을 비교하므로 조건이 완전히 같은 쌍이 아니다.

## 13. 생성형 AI 사용 고지

이 프로젝트의 코드 작성, 실험 실행 보조, README·발표 자료 초안 작성에 Anthropic Claude (Claude Code) 를 사용했다.
모든 코드는 서버에서 실제 실행해 확인했고, 새 채점 스크립트는 이전 공식 채점 결과를 정확히
재현하는지 검증했다. 실험 설계 결정과 결과 해석의 최종 책임은 본인에게 있다.
