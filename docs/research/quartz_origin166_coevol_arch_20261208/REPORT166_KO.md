# Quartz Origin166 종합 연구 보고서 — 게임 일반적 이질 CPU–GPU 신경망 아키텍처와 수학적 MCTS 공진화

- **연구 라운드**: Quartz Origin166 (`research/quartz-origin166-coevol-arch-20261208`)
- **부모 기준점**: Origin165 최종 인증 커밋 `d78ae4cbe8c38544ad6e25631aeddf92d314b958` (`MATHHARNESS165` 1,251개 컨텍스트)
- **실행 환경**: 로컬 워크스테이션 `cosmosapjw` (AMD Ryzen 9 5900X 12C/24T AVX2/FMA, 62 GiB RAM, NVIDIA GeForce RTX 3070 8 GB, Linux, PyTorch 2.11.0+cu128)
- **단계 완료**: 이론 10단계(`R01–R10`) + 코딩 10단계(`C01–C10`), 총 **20/20 단계 완료·게시·백업·복원 검증 완료**
- **동결 예측 판정 (`PREDICTIONS166.json`)**: **15개 중 9개 성립(Held) / 6개 반증(Refuted) / 0개 미검증** (`surprise_rate = 40.0%`, 동결 계약 `PREDICTIONS166_FROZEN.json` SHA-256 `d93dae8f...` 불변)
- **수렴 판정 (`CONVERGENCE166.json`)**: **`more focused work needed`** (엔지니어링·기존 6개 라인 `converged`, CPU 동적 관측기 `converging`, GPU QCN-RT·수학적 컨트롤러·자가대국 공진화 3개 라인 `exploring`, 원 `P2` 분리·미승격 유지)

---

## 1. 핵심 요약 (Executive Summary)

Quartz Origin166은 제한된 계산 자원 안에서 **게임별 하이퍼파라미터 튜닝 없이(game-agnostic)**, **외부 교사 모델 없이(`I9 = 0`)**, 7개 게임 패밀리(`TicTacToe`, `Othello6/8`, `Connect4`, `Hex5`, `Chess`, `Gomoku7/15`, `Go9 CN`) 전반에 걸쳐 **명시적 수학적 MCTS 컨트롤러**, **초경량 동적 CPU 탐색 관측기(L1 캐시 상주 Rust AVX2/FMA)**, 그리고 **Quick-CapsNet Relational Transformer (`QCN-RT`) GPU 신경망**을 공동 진화(co-evolution)시키고, 그 가설들을 반증 가능한 6개 사전 등록 실험(`Experiment A–F`)으로 검증하였다.

### 검증된 핵심 성과 (Confirmed Breakthroughs)
1. **7번째 게임 패밀리 네이티브 비트보드 Othello 및 제로 회귀 엔진 (`P1`, `P12` 성립)**:
   - `src/games/othello.rs`로 구현한 비트보드 `Othello8`이 OpenSpiel `pyspiel.load_game("othello")`와 **500게임(30,246수, 강제 패스 253회) 전수 0 불일치**를 달성했다.
   - 기존 Origin165 `QUARTZ165_V5_EB=1` 경로와 **5개 패밀리 60개 레코드 0 불일치**, `git archive HEAD` 클린룸 릴리스 재빌드가 `C02` `mcts_demo166`과 **SHA-256 비트-동일**(`35d29c70493d5f3884b50f083fda8a3e465d9d3cd99b219f9fdc64110a1290bd`), 전체 릴리스 Rust 단위 테스트 **876/876 통과(0 실패)**를 달성했다.
2. **탐색 대리 지표와 실제 종국 이득 간의 괴리 실증 (`P3` 성립, Exp A)**:
   - 7개 게임 패밀리 `3,520`건의 무교사 짝지은 반사실적 분기(`Branch A vs Branch B`)에서 양의 MCTS 대리 이득(`surr > 0.01`) 중 **`6.36%` (`11/173`; Chess `25.0%`, Othello6 `14.8%`)**가 실제로는 **음의 종국 의사결정 이득(`G < 0`)**을 산출함을 실증했다.
3. **서브-2마이크로초 `Plastic-CTM` CPU 탐색 관측기와 7-Fold 미학습 게임 패밀리 전이 (`P4`, `P5` 성립, Exp B & E)**:
   - 7종의 CPU 관측기(`Stat`, `MLP`, `LSTM`, `LSTM+Joseph-Ridge`, `CTM`, `Plastic-CTM`, `CMM-Koopman`) 모두 Rust AVX2/FMA 배치-1 지연시간 **`0.024–1.962 us/tick`**(`Plastic-CTM = 0.801 us/tick`, `25 us` 상한 대비 **>12.7배 여유**) 및 PyTorch 대비 **최대 절대 오차 `9.54e-7`**(`< 1e-5`)을 달성했다.
   - `Plastic-CTM`은 **LSTM 예측을 통제한 이후에도 잔차 MSE를 통계적으로 유의미하게 추가 감소**시켰다(`diff = -0.001497`, 단측 상한 `u95 = -8.61e-5 < 0`, `sig = True`).
   - 7개 게임 패밀리를 하나씩 완전히 제외하고 평가한 **7-Fold LOFGO zero-shot 전이**에서 학습 관측기들이 분석적 `StatObserver`(`+4.346`)를 모든 미학습 게임에서 압도했다(`LSTM+Ridge -1.762`, `Plastic-CTM -1.554`).
   - 특히 Exp E 실제 온라인 대국에서, **완전히 미학습된 게임 패밀리에 투입된 `LOFGO Plastic-CTM`**이 오프라인 가우시안 NLL 1위였던 `MLP`(`0.4554`)를 **`+7.44 pp` (`+51.8 Elo`)** 끌어올려 **`0.5298`**로 `ResNet-SE + Fixed-V5eb` 기준선을 앞질렀다(관측기 오버헤드 **`0.0076%`**, 피크 VRAM **`585 MiB`**, `P11` 성립).
4. **GPU `QCN-RT`의 정확한 대수적 대칭성 (`P6` 성립, Exp C)**:
   - 7개 패밀리(단일 합법 수 `L=1` 포함) 전반에서 토큰 치환($S_N$) 가치 불변성 오차 **`5.96e-8`**, 합법 행동 치환($S_L$) 로짓 등변성 오차 **`7.45e-8`**, 불법 수 확률 질량 **`0.0`**을 검증했다.
5. **사건-구동 블록 게이팅(`EventDriven-BlockGate`)과 루트 전이 기억 전달의 발견 (Exp D)**:
   - `EventDriven-BlockGate`가 탐욕적 2-스텝 GPU 호출을 억제하여 `NonMyopic-2Step-PD`를 **7개 패밀리 매크로 `0.6190` (최저 패밀리 `0.500`, Hex5 `11–1`, Othello6 `9–3`, Connect4 `8–4`)**으로 압도하면서도 wall-clock 시간을 `6.5–9.3%` 덜 사용했다.
   - 루트 전이 시 감쇠된 관측기 상태를 전달하는 `selective_transfer`가 `hard_reset`을 **`0.5417`**로 상회했다.

### 정직하게 반증된 가설과 원인 규명 (Honest Refutations & Root-Cause Diagnoses)
본 연구는 `R10`에서 동결한 기준을 단 하나도 사후 완화하지 않았으며, 6개 가설(`P7–P10`, `P13–P14`)이 반증된 물리적·수학적 메커니즘을 정확히 규명했다:
1. **`P7` 반증 (`K=16`에서 `q_p95` 감소 `0.68%`, 강제 수 오류 감소 `1.85% < 15%`)**: 다만 좁은 병목 **`K=4`** 스윕에서는 Direct Readout이 강제 수 오류를 **`-20.5%`**(`0.643 -> 0.511`) 줄이고 Top-1 정확도를 **`+54.4%`** 끌어올려 §13 병목 이론 자체는 좁은 $K$ 영역에서 확인되었다. `K=16`에서의 희석은 3층 Transformer를 통과하며 캡슐 유효 랭크가 `1.45–1.58`로 붕괴한 데 기인한다.
2. **`P8` 반증 (`N=225` 지연시간 `3.40 vs 3.34 ms`, Channel SE 랭크 `-16.6%` 하락)**:
   - **밀집 $O(N^2)$ 스템 루프라인 병목**: `RelationalStem`이 캡슐 축약 이전에 $N \times N$ 밀집 관계 행렬 곱을 수행해 FlashAttention 절감을 상쇄했다(반면 Transformer 없는 `qcn_only`는 `2.58 ms`로 `1.29배` 빠르며 공유-7 Top-1 `46.3%`·Val MSE `0.1077` 1위를 기록).
   - **SE 배치의 결정적 차이**: 전역 캡슐 채널/그룹 SE(`se_ch = 1.32`, `se_grp = 1.08`)는 랭크 붕괴를 악화시켰으나, 국소 행동 판독을 변조하는 **`local_mod` SE**는 유효 랭크를 **2.6배(`1.58 -> 4.11`)** 회복시키고 QCN-RT 최저 강제 수 오류(`0.575`)와 정책 CE(`2.779`)를 달성했다.
3. **`P9` 및 `P10` 반증 (`NonMyopic-2Step-PD`의 과도한 GPU IPC 호출)**: `8 ms/move` 예산에서 4개 동시 GPU 서버 환경의 밀집 스템 GPU IPC(`25–73 ms`)가 대형 보드(Chess, Go9, Gomoku)의 0번 블록에서 이미 예산을 소진했고, 소형 보드에서는 `NonMyopic-2Step-PD`가 추가 GPU IPC를 과도하게 트리거하여 요인 주효과 `-8.18 pp`의 손실을 야기했다(`111_full = 0.4554`). 반대로 3-요인 상호작용 시너지는 **`+5.65 pp`** 양수였고, `EventDriven-BlockGate`(`0.6190`)와 `LOFGO Plastic-CTM`(`0.5298`)이 정확한 해법을 제시했다.
4. **`P13` 및 `P14` 반증 (소량 자가대국에서의 2D 컨볼루션 귀납 편향 우위)**:
   - 100% 무교사(`I9 = 0`) 자가대국에서 `qcn_coevol`은 랜덤 `Gen0` 대비 **`0.6250`**(`+89 Elo`), 동일 포지션 수(`1,334`개)에서 `qcn_base` 대비 **`0.6167`**(Othello6·Pons 정확 오라클 후회 동시 감소)을 달성했고, 외부 진단에서도 Pons 최적수율 `50% -> 60%`, OpenSpiel Othello8 `8.3% -> 25.0%`로 학습을 실증했다.
   - 그러나 `ResNet-SE`에서는 공진화 데이터가 `0.3500`으로 하락해 통합 매크로 `P13`이 `0.4833(<0.53)`으로 반증되었고, 동일 누적 wall-clock 비교(`P14`)에서는 빠른 추론(`2.30 ms`)과 2D 공간 귀납 편향을 가진 `ResNet-SE`가 밀집 스템 `QCN-RT`를 `0.7667 vs 0.2333`으로 크게 앞섰다.

---

## 2. 이론 정초(`R01–R10`) 및 수치 검증 요약

`theory_probes166.py` 9/9 수치 프로브 전부 통과(`112.51 s` CPU / `22.34 s` wall):
- **R01 (상관 가우시안 + 3-분위수 VOC)**: 공통 이동 불변 오차 `0.0`, 몬테카를로 최대 오차 `5.86e-4`, 완전 상관 VOI `5.4e-178`, 전술 스파이크 오차 가우시안 대비 `3.37배` 감소.
- **R02 (3계층 VOC 및 반례 구성)**: 대리 이득 `+0.0981` 대비 실현 종국 이득 `-0.5980 < 0` 반례(CE1) 및 1-스텝 근시안 정지(`V1 = 5.65e-14`) 대비 2-스텝 이득(`V2 = +0.380`) 반례(CE2) 수치 증명.
- **R03 (모리-츠반치히 비마르코프 메모리 & Joseph 대칭화 릿지)**: 3-lag 메모리 MSE `29.92%` 감소; Sherman–Morrison + Joseph 대칭화 갱신이 악조건 행렬에서도 Cholesky와 `3.82e-17` 오차로 일치.
- **R04 (`Plastic-CTM` & 발산 후보 `CMM-Koopman`)**: CTM 서브샘플 동기화 FLOPs `32배` 절감, `Plastic-CTM` `1000x` 충격에서도 Frobenius 노름 `0.500` 엄격 유계, `CMM-Koopman` 과도/준안정 국면 `20.68배` 분리.
- **R05–R06 (`QCN-RT` 대칭성, Direct Readout, Generalized SE)**: 참조 `RefQCNRT` 치환 오차 `<= 2.98e-7`, `N=225/361` 이론 어텐션 비율 `6.79x / 11.02x`, 전역 전용 `K=8`의 강제 수 블런더율 `73.2% -> 2.1%`(`34.7배` 감소).
- **R07–R08 (2-스텝 Primal-Dual, Conformal LCB & 공동 공분산)**: 2-스텝 Primal-Dual 및 LCB 후회 `0.178 -> 0.000`; 독립 샘플링의 가짜 flip 과대추정 `3.55배` 제거.
- **R09–R10**: CPU 관측기 L1 캐시 상주(`874–6,986` 파라미터) 설계 및 15개 불변 예측 계약(`PREDICTIONS166_FROZEN.json`) 동결.

---

## 3. 실험 `A–F` 상세 결과표

### 3.1 Experiment A (`C03`) & Experiment B (`C04`) — 반사실적 VOC와 CPU 관측기
- **Exp A**: 9개 레인(7개 패밀리), `880` 루트 / `3,520` 반사실적 분기, `macro_std_G = 0.1746`, `P(G < 0 | surr > 0.01) = 11/173 = 6.36%` (`P3` 성립).
- **Exp B**: `176` 홀드아웃 시퀀스(`704` 분기) + 7-Fold LOFGO + Rust AVX2/FMA 전수 패리티(`64` 시퀀스 × 10 출력 헤드):

| 관측기 | 파라미터 | Rust 지연 (`us/tick`) | Rust 패리티 오차 | Pinball (`q10/50/90`) | Flip BCE | Gain MSE | 7-Fold LOFGO 복합점수 | LSTM 이후 추가정보 (`u95`) |
|---|---:|---:|---:|---:|---:|---:|---:|---|
| `stat` | 0 | 0.024 | exact | 0.02983 | 0.5629 | 0.06298 | +4.3462 | — |
| `mlp` | 970 | 0.547 | `9.54e-7` | 0.02863 | 0.1910 | 0.05866 | -1.8957 | — |
| `lstm` | 6,986 | 1.959 | `9.54e-7` | 0.02526 | 0.1912 | 0.05836 | — | baseline |
| `lstm_res` | 6,986 | 1.962 | `9.54e-7` | **0.02524** | 0.1899 | 0.06100 | -1.7617 | `+1.16e-4` (NS) |
| `ctm` | 2,154 | 0.739 | `9.54e-7` | 0.02604 | 0.1908 | 0.05832 | — | — |
| `plastic_ctm` | 2,154 | **0.801** | **`9.54e-7`** | 0.02555 | **0.1888** | **0.05822** | -1.5542 | **`-8.61e-5` (유의)** |
| `cmm_koopman` | 1,418 | 1.450 | `9.54e-7` | 0.02764 | 0.2094 | 0.05831 | -1.3571 | `+8.80e-5` (NS) |

### 3.2 Experiment C (`C05`) — GPU `QCN-RT` 9종 아키텍처 및 단일 패밀리 비교
- **대칭성 (`P6` 성립)**: 가치 불변 오차 `5.96e-8`, 로짓 등변 오차 `7.45e-8`, 불법 수 확률 질량 `0.0`.
- **공유-7 핵심 지표**: `qcn_only`(`360K` params)가 공유-7 Val MSE **`0.1077`** 및 Top-1 **`46.3%`**, `N=225` `2.58 ms`로 `token_transformer`(`3.34 ms`)를 23% 앞섰고, `qcn_rt_direct_se_loc`이 유효 랭크 **`4.11`**(vs `se_ch 1.32`, `se_grp 1.08`) 및 최저 강제 수 오류 **`0.575`**를 기록했다.
- **단일 패밀리**: `go9_cn`(`81.5%` vs `42.6%` Top-1, MSE `4.1e-7` vs `6.4e-6`), `gomoku7`(MSE `0.289` vs `0.444`, Top-1 `22.2%` vs `18.1%`)에서 `qcn_rt_direct_se`가 `resnet_se`를 앞섰다.

### 3.3 Experiment D (`C06`) & Experiment E (`C07`) — 1,512게임 동일 wall-clock 토너먼트
- **Exp D (`648`게임)**: `EventDriven vs NonMyopic = 0.6190` (`min_fam = 0.500`), `Selective Transfer vs Hard Reset = 0.5417`, `NonMyopic vs Fixed-V5eb = 0.5268`, `NonMyopic vs Uncertainty = 0.5089`, `NonMyopic vs Myopic = 0.4315` (`P9` 반증).
- **Exp E (`864`게임, 2×2×2 요인 설계)**:
  - `111_full_coevol` (`NonMyopic + MLP + QCN-RT`) = `0.4554` (`worst = 0.208`, `P10` 반증).
  - Yates 주효과: `Controller = -8.18 pp`, `Observer (MLP) = -0.45 pp`, `GPU (QCN-RT) = +0.15 pp`, **3-요인 시너지 = `+5.65 pp`**.
  - **미학습 패밀리 `LOFGO Plastic-CTM` 온라인 = `0.5298` (`+7.44 pp` / `+51.8 Elo` vs `MLP`, `worst = 0.417`, Gomoku15 `12–0`, Connect4 `8–4`, Othello8 `8–4`)**.
  - **하드웨어 (`P11` 성립)**: 피크 VRAM **`585.0 MiB`**, 관측기 오버헤드 **`0.0076%`**, 정적 GPU 캐시 적중률 **`25.90%`**.

### 3.4 Experiment F (`C09`) — 100% 무교사(`I9=0`) 5-패밀리 자가대국 공진화 & 분리 외부 진단
- `Gen0 -> Gen2` 무교사 향상(`qcn_coevol`): **`0.6250`** (`+89 Elo`).
- **동일 포지션 수 (`1,334`개/arm, `P13` 반증)**: `qcn_coevol vs qcn_base = 0.6167` (`Othello6` 정확 후회 `0.250 -> 0.225`, `Pons` 정확 후회 `0.650 -> 0.550`), `resnet_coevol vs resnet_base = 0.3500` (`Othello6` 후회 `0.150 -> 0.125`), 통합 매크로 `0.4833 < 0.53`.
- **동일 누적 wall-clock (`43.42 s vs 54.46 s`, `P14` 반증)**: `qcn_coevol vs resnet_base = 0.2333 < 0.53`.
- **엄격 분리 외부 엔진 진단 (`diagnostic_only = True`, MathHarness 경험 점수 0)**:
  - `Pons c4solver` 최적 WDL 비율: `Gen0 50.0% -> Gen2 60.0%` (정확 WDL 후회 `0.875 -> 0.700`).
  - `OpenSpiel Othello8` 대 기동력 상대: `Gen0 8.3% -> Gen2 25.0%` (`3.0배`).
  - `GNU Go 3.8` `go9_cn` 중반 패스 확률: `Gen2 9.79%` (Origin167에서 Go STN 장벽 가중치 강화 필요 확인).

---

## 4. 4-버킷 엄격 분리 계산 회계 (`EVIDENCE166.json`)

| 계산 버킷 | 총 소요 시간 (초) | 포함 범위 (상호 배타적) |
|---|---:|---|
| **1. Science CPU** | **4,965.28 s** | `R01–R10` 수치 프로브(`112.51s`), `C01`/`C02` 검증(`6.73s`), Exp A–F CPU 및 GPU 실행 호스트 CPU(`4,846.04s`) |
| **2. Science GPU (RTX 3070)** | **658.65 s** | `C01` 경합 벤치(`1.84s`), Exp B 관측기(`70.92s`), Exp C GPU 9종+스윕(`453.14s`), Exp F 자가대국(`134.58s`) |
| **3. Engineering CPU** | **1,044.93 s** | `C02` 릴리스 빌드+단위 테스트(`534.32s`) + `C08` 클린룸 재빌드+876개 전체 테스트(`510.61s`) |
| **4. Backup & Verification CPU** | **3.01 s** | 20개 단계 체크포인트 번들·CAS 스냅샷(`2.44s`) + `C10` 복원 검증(`0.57s`) |

---

## 5. `MathHarness166` (`1,271` 컨텍스트), 배포 준비도 및 차기 라운드(`Origin167`)

- **`MathHarness166`**: `1,251`개 계승 컨텍스트 + `20`개 `final165` 후보 = **`1,271`개 컨텍스트**(`dry == real` 완전 일치), 경험 이벤트 `13`건(`+6 / 0:6 / -1`) + 진단 이벤트 `9`건(`0.0` 점수), 최대 KL **`0.001120 nats <= 0.025 nats`**, `original_P2_promoted = False`, `judgments_enter_scores = False`, 단위 테스트 **`25/25` 통과**.
- **배포 준비도 판정**:
  - **`D2` (엔지니어링·관측기 인프라)**: `mcts_demo166` 비트-동일 빌드, `876/876` 테스트, `0/500` Othello8 패리티, `0/60` V5_eb 무간섭, `0.80 us` `Plastic-CTM` (`9.54e-7` 패리티, `585 MiB` VRAM).
  - **`D1` (보류 — 연구 지속)**: 밀집 스템 `QCN-RT-Direct-SE` 및 탐욕적 `NonMyopic-2Step-PD`는 `P7–P10, P13–P14` 반증에 따라 상용 승격을 보류한다.
  - **원 `P2`**: 분리 및 미승격 상태 유지.
- **차기 라운드(`NEXT167.md`) 핵심 방향**: Origin166의 3대 실증 발견(`EventDriven-BlockGate` `0.6190`, `Plastic-CTM` `0.80 us`/LOFGO `0.5298`, `ResNet-SE` 빠른 2D 지역 스템 + `QCN-Only` `46.3%` / `local_mod` 랭크 `4.11`)을 결합한 **희소 지역-컨브/그래프 스템 + `QCN-Only`/`local_mod` 하이브리드 GPU 백본 + 비동기 배치 `EventDriven-Plastic-CTM` 컨트롤러**로 `Origin167`을 설계한다.
