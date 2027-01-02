# Quartz A8 | Stockfish 승률 기반 Elo 1000 평가기 및 수읽기 확정 사실·신경망 가치 분리 보고서

2027년 1월 2일 KST · CLIPR-Net · **감독형 훈련 및 Stockfish 자동 평가 가동 / 챔피언 교체 및 공개 배포 보류 (`HOLD`)**

A7(`f57b17a3de40947acdcf51caeaeb56c18fb4ecab`) 이후의 후속 개발로, (1) 인간 대국 코호트(`A7HUMAN: no_human_games`)에 의존하지 않고 **고정된 Stockfish 16 `UCI_Elo=1320` 앵커와의 승률**로 Elo 1000 도달 여부를 순차 검정·봉인하는 평가 및 외부 상대 중단 게이트를 설계·이식했고, (2) A7 §4의 권고에 따라 **수읽기 확정 사실(1수 메이트 `+1.0`, 2수 필패 `-1.0`, FIDE 3회 반복·50수 청구 무승부 `0.0`)**과 **자연 종국 기반 신경망 가치 추정**을 코드 수준에서 분리해 RTX 3070 Ti GPU 훈련·비교 실험 및 실전 Stockfish-1000 캠페인을 완료했다.

---

## 1. 기준선 및 무결성 체인

- 브랜치: `research/quartz-v13-a8-20270102` (기존 `research/quartz-v13-a7-20270101`은 `f57b17a3de40947acdcf51caeaeb56c18fb4ecab` 그대로 보존)
- A8 수정 대상 기존 파일 5건(`quartz/evaluation.py`, `src/games/chess.rs`, `src/mcts_server.rs`, `tools/v13/a7_sources.py`, `tools/v13/a7_review.py`)은 `docs/research/quartz-alpha8-20270102/sources/*.before`에 원본 A7 바이트를 보존하고 `tools/v13/a8_sources.py`로 양방향 SHA-256 핀을 연결했다.
- `bash tools/v13/a7.sh verify`(과거 165개 A6 노드 + 6개 A7 노드 + `proof_epd: 384`)와 `bash tools/v13/a8.sh verify`가 모두 통과하도록 유지했다.
- A8 Rust 릴리스 바이너리: `$B2/a8/release/mcts_demo` (SHA-256 `4fd993674ce5b6f05184a67632b2d00cdea9def180bccadd02f3619c477f5099`)
- Stockfish 16 바이너리: SHA-256 `00628bd9c9855c1b7ff93d7f8d51b413586cdc6336fe637f9a14a61531a05aca`
- **인간 대국은 0국이며 `human_elo`는 `null`이다.** Teacher-student distillation이나 로컬 LLM은 사용하지 않았다.

---

## 2. Stockfish 승률 기반 Elo 1000 평가 수학적 설계 및 이식 (`A8SF1000`)

### 2.1 핵심 제약과 로지스틱 목표 승률 변환
Stockfish 16의 공식 강도 제한 옵션 `UCI_Elo`는 `[1320, 3190]` 범위만 허용하므로 `UCI_Elo=1000`을 직접 설정할 수 없다. 사전 탐색 실험에서 `Skill Level=0, nodes=1`조차 `UCI_Elo=1320` 대비 약 1212 Elo 수준으로 강했다. 따라서 고정 기울기 `400 * log10` 로지스틱 Bradley–Terry / Elo 법칙을 적용해, Stockfish 공식 하한 앵커 $R_{\text{anchor}} = 1320$ (`UCI_LimitStrength=true, UCI_Elo=1320, Threads=1, Hash=16`)에서 목표 등급 $R_{\text{target}} = 1000$이 갖는 정확한 기대 승점률을 정의했다.

$$
p^\star(R_{\text{target}} \mid R_{\text{anchor}}) = \frac{1}{1 + 10^{(R_{\text{anchor}} - R_{\text{target}})/400}} = \frac{1}{1 + 10^{0.8}} \approx 0.13680688860321 \;(13.6807\%)
$$

### 2.2 순차 영구 유효(Anytime-Valid) 검정 및 봉인 규약
- 통계 단위: 미사용 8-ply 합법 개시 $i$마다 후보 백·흑 양 좌석을 치른 평균 승점 $X_i \in \{0, \frac14, \frac12, \frac34, 1\}$.
- 기존 Quartz A5/A6 유계 혼합 e-process(`quartz/panel_elo.py`)를 그대로 재사용하며 시도 번호 $k$에서 양측 위험 예산 $\alpha_k = 0.05 / [k(k+1)]$, 장벽 $\log(2/\alpha_k)$를 적용한다.
- 추정 지수 및 구간: $\hat{R}_{\text{SF}}(p) = R_{\text{anchor}} + 400\log_{10}\frac{p}{1-p}$ (`p=0` 또는 `1`에서 무한 끝점은 `null`, 단 `upper < 1`이므로 전패 시에도 유한한 상한 Elo 산출 가능).
- 판정: **`sf_1000 = (spec["target"] == 1000 and lower > p*)`**.
- 위변조 차단: `quartz/chess_stockfish.py`는 2단계 사전 등록·사후 영수증(`stamps` / `audit`), Stockfish SHA-256, `UCI_LimitStrength=true`, `UCI_Elo` 일치, 개시 노출 배제, LF 표준 SAN PGN 재생 및 `claim draw` 정당성 검증을 모두 강제한다.
- 진입점:
  - Python API: `quartz.evaluation.evaluate_stockfish` / `TrainingEvaluator.evaluate_stockfish`
  - CLI: `quartz-eval --stockfish [--stamps] ...` / `bash tools/v13/a8.sh stockfish ...`
  - 외부 상대 중단 게이트: `tools/v13/a8_cycle.py:permit()`은 `report["sf_1000"] == True`이며 Stockfish SHA-256·후보 해시·배제 목록이 일치할 때만 외부 Stockfish 훈련 대국을 영구 중단(`opponent_allowed -> False`)한다.
  - 다단 진단 브리지: `quartz.chess_stockfish.calibrate_ladder()`는 `ScaleCalibrator(slope a=1.0)`로 `random`–Quartz–`sf_s0_n1`–`sf_1320`–`sf_1450`을 하나의 연결 성분으로 맞춰 1000점 미만 영역의 연속적 진단 추정치를 제공한다(`diagnostic_only=True`, `sf_1000` 판정을 덮어쓰지 않음).

---

## 3. 수읽기 확정 사실·신경망 가치 분리 및 GPU 실험 결과 (`A8VALUE`, `A8CYCLE`, `A8DUEL`)

### 3.1 Rust 코드 변경
- `src/games/chess.rs`:
  - `search_claim_root_ply: Option<u16>` 추가(기본 `None`으로 기존 의미 100% 보존). `enable_descendant_claim_draws()` 활성화 시 루트는 비종국을 유지하되 탐색 트리 내부의 3회 반복·50수 청구 가능 노드를 정확한 `0.0` 무승부로 평가한다(체크메이트 판정 우선).
  - `forced_loss_in_two_witness()`: 1수 메이트 부재 확인 후 모든 합법 방어에 1수 메이트 응수가 존재하는지 killer cache로 고속 증명한다.
- `src/mcts_server.rs`:
  - 요청에 `claim_draw_policy` / `certify_tactical_facts` 불리언이 켜졌을 때만 `tactical_fact` (`mate_in_1` `+1.0`, `forced_loss_in_2` `-1.0`, `claimable_draw` 시 `root_value < -0.05`이면 `claim_draw: true, exact_value: 0.0`)를 반환한다. 기본 요청의 응답 바이트는 변경하지 않았다.

### 3.2 GPU 훈련(`a8_engine01`) 결과
- **합성 ±1 증명 행을 제거한 순수 자연 종국 데이터만**으로 `G1`에서 2세대 훈련(`E1`, `E2`).
  - `E1`: `20faf2abfea363923669bc338141c229537b9dbbb73bc240230019ee14e56046` (`2,247`행, `36` 스텝, 패널 Elo **`+136.97`**, `27W-12D-9L`)
  - `E2`: `f965ab76b89addeb1be3195062d3982b91c2a5ee958b4f8522e2e87d6a1e0254` (`2,349`행, 누적 `73` 스텝, 패널 Elo **`+145.47`**, `29W-9D-10L`, **`without_random: 0.5469 (+32.67 Elo)`** — A7 `F2` `+104.37` / `-10.86` 대비 개선)

### 3.3 비전술 가치 오차 및 384개 증명 국면 비교 (`VALUE_SEPARATION.json`)
|모델|비전술 `quiet_mse` (307개)|상수 0 기준 (`zero_mse`)|`proof3` 원시 신경망 MSE|
|---|---:|---:|---:|
|`C2` (A6 기준)|0.116368|0.058632|0.926636|
|`C3_mixed_proof` (A7 혼합)|0.135340|0.058632|1.083227|
|`C3_no_proof_masked` (A7 마스크)|0.102724|0.058632|1.160079|
|**`C3_pure_natural` (A8 동일 자료 대조)**|**0.094045**|0.058632|**0.973759**|
|`F2_a7_mixed` (A7 혼합)|0.125954|0.058632|1.135979|
|`E1_a8_natural` (A8 1세대)|0.370851|0.058632|1.345209|
|**`E2_a8_natural` (A8 2세대)**|**0.098214**|0.058632|1.018323|

- **A8 수읽기 확정 사실 경로(`ONE+TWO+THREE`, 192쌍 = 384개 EPD)**: `mate_top1 = 192/192`, `mate_certified = 192/192`, `loss2_certified = 192/192`, **`certified_mse = 0.0`**.
- **한계 명시**: 순수 자연 학습으로 A7의 혼합 열화는 해소했으나, `quiet_mse`(0.0940–0.0982)는 여전히 상수 0 예측(`0.058632`)보다 크다. 장기 훈련 데이터 확대가 필요하다.

### 3.4 동일 조건 대국 및 반복 무승부율 (`EQUAL_COST_DUEL.json`, `E2/a8` vs `F2/a7`)
|시간 조건|승·무·패|승점률|Elo 차이 (조건부 구간)|반복·청구 무승부율|벽시계 시간|E2 / F2 8ms 초과|
|---|---:|---:|---:|---:|---:|---:|
|`virtual` (4블록, 32국)|11·14·7|56.25%|+43.66 [−165.22, +230.11]|34.38% (11/32)|18.20s|1 / 3|
|`wall` (8ms, 32국)|8·15·9|48.44%|−10.86 [−126.11, +108.12]|46.88% (15/32)|25.11s|0 / 0|

---

## 4. 실전 봉인 Stockfish-1000 캠페인 및 다단 BT-MLE 래더 결과

### 4.1 공식 Stockfish-1000 캠페인 (`SF1000_AUDIT.json`, `UCI_Elo=1320`, $p^\star = 0.136807$)
- `spec_sha`: `ed294f89c7d3cc7872116c23fd715bc6ffe826aed6eae838e9cf2144af1ad45f`
- `final_receipt`: `6cfc0927874d7dc7dcb4b168410cfc36c8f1a296190fc3bbb999a1a984dc234b`
|시도|후보 (엔진)|승·무·패|승점률|유한 상한 승점 (Elo 상한)|`sf_1000` 판정|
|---|---|---:|---:|---:|---|
|1|`F2` (`a7`)|0·0·32|0.0000|0.2692 (1146.51)|`false`|
|2|`E2` (`a8`)|0·0·32|0.0000|0.3187 (1187.98)|`false`|

### 4.2 다단 Stockfish-Anchored BT-MLE 진단 래더 (`SF_LADDER.json`, 고정 기울기 `a = 1.0`, 오프셋 `b = +913.33`)
- 연결 성분 1개, 총 12개 매치 엣지, 최대 엣지 확률 잔차 `0.0489`, 앵커 잔차 `sf_1320: +44.5 / sf_1450: -44.5`.
|참가자|보정 Stockfish Elo (진단)|SE|대국 수|주요 전적|
|---|---:|---:|---:|---|
|`sf_1450`|1405.5|117.7|16|`sf_1320` 상대 8W-2D-6L|
|`sf_1320`|1364.5|90.1|32|`sf_s0_n1` 상대 11W-1D-4L|
|`sf_s0_n1`|1212.4|59.7|80|Quartz 4종 상대 58W-6D-0L|
|**`E2` (A8)**|**788.5**|87.2|48|`F2` 상대 3W-12D-1L, `random` 16W-0D-0L, `sf_s0_n1` 0W-1D-15L|
|`G1`|780.2|87.4|48|`G0` 상대 5W-7D-4L, `random` 16W-0D-0L|
|`G0`|763.5|87.7|48|`random` 15W-1D-0L|
|`F2` (A7)|755.0|87.9|48|`random` 15W-1D-0L, `sf_s0_n1` 0W-2D-14L|
|`random`|237.0|101.1|64|—|

`E2`는 현재 Stockfish 척도 기준 약 **788.5 Elo** (`SE 87.2`)로 `F2`(755.0) 대비 +33.6 Elo 높고, 목표 `1000` Elo까지는 약 **211 Elo** 격차가 남아 있다. 따라서 `release`는 **`HOLD`**, 외부 Stockfish 훈련 대국 중단 조건(`sf_1000`)은 아직 미충족 상태를 정직하게 유지한다.

---

## 5. 재현 명령

```bash
cd /home/cosmosapjw/quantum/research/quartz_v13_a7_20270101
bash tools/v13/a7.sh verify
bash tools/v13/a8.sh verify
./venv/bin/quartz-eval --self-test
./venv/bin/quartz-eval --stockfish \
  docs/research/quartz-alpha8-20270102/SF1000_CAMPAIGN.json \
  docs/research/quartz-alpha8-20270102/SF1000_WITNESS.json \
  --candidate f965ab76b89addeb1be3195062d3982b91c2a5ee958b4f8522e2e87d6a1e0254 \
  --spec ed294f89c7d3cc7872116c23fd715bc6ffe826aed6eae838e9cf2144af1ad45f \
  --receipt 6cfc0927874d7dc7dcb4b168410cfc36c8f1a296190fc3bbb999a1a984dc234b
bash tools/v13/a8.sh engine   # 대화형 UCI (E2 + A8 서버 기본 고정)
```
