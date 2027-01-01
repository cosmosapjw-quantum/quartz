#!/usr/bin/env python3
"""Close the bounded153 research artifacts; publication/readback remain separate."""

from pathlib import Path
import datetime, json, math, re
from common153 import D, ROOT, RUN, PD, BASE, BR, read, write, sha, git
import harness153 as H

results = read(D / "RESULTS153.json")
repeated = read(D / "REPRO_RESULTS153.json")
external = read(D / "EXTERNAL_RESULTS153.json")
audit = read(D / "AUDIT153_FINAL_02.json")
assert (
    audit["status"] == "PASS_SCOPED" and not audit["missing"] and not audit["failures"]
)
assert repeated["raw_cells"] == 3312 and results["training"]["fits"] == 184
assert read(D / "C10_HAZARD153.json")["checks"]["grid_cases"] == 1024

c10 = r"""# C10 — bounded decision, new retention law, and standalone closure contract

The153 research calculations are closed: ten theory stages and the coding implementation, actual training, heterogeneous games, repeated cost measurements and independent reconciliation have concrete artifacts. The selected implementation is an exact demand journal with guarded physical-forward reinvestment. Fixed-logical behavior is preserved; observed CPU and finite-panel learning effects have separate evidence. Production defaults remain unchanged because equal-CPU learning/strength and fresh-panel generalization have not been established.

New concrete mutation N153-C10: epoch-hazard-aware finite-horizon retention. Compatible hits arrive at rate lambda, their conditional mean net CPU saving is g, an independent irreversible epoch invalidation time has exponential hazard mu, and the horizon is H. Holding costs h CPU-seconds per wall-second and initial extra ownership/write work costs w CPU-seconds. Alive time is min(H,T_epoch), with expectation integral_0^H exp(-mu*t)dt. Conditional Poisson expectation then gives

E[netCPU]=(lambda*g-h)*(1-exp(-mu*H))/mu-w.

At mu=0 the factor is H. All rates use wall seconds; g and w use CPU seconds. If lambda*g<=h, a positive write cost cannot be recovered in this model. Already acquired records use incremental w=0; old acquisition cost is not charged again. hazard153.py uses expm1 for stable small-mu evaluation and checked1024parameter combinations, the zero-horizon/zero-hazard limits and hazard monotonicity. The example profit is a conditional mathematical calculation, not a fitted153CPU result. Poisson arrival, independent epoch lifetime and cost stationarity have not been established by the fixed pilot; byte-cap competition needs an additional model. This prototype receives no empirical credit.

The final report, all20candidate statuses and the selected154scope are published with this stage. The final archive is then verified from its own bootstrap helper, standalone BASE plus cumulative delta, all current/historical CAS objects, file modes and a relocated asset mirror. The actual readback receipt is generated after the commit so it identifies that immutable target. The copied native binary must perform both terminal/no-model handling and a nonterminal physical153 B=4 search using the copied trained R model. This validates executable recovery of the declared core; it does not claim a full OS/venv image, external-engine rerun or Dropbox cloud synchronization.
"""
(D / "C10.md").write_text(c10)
before = read(H.PATH)
if "C10" not in [x["stage"] for x in before["stage_history"]]:
    H.update(
        "C10",
        {
            "id": "N153-C10",
            "name": "epoch-hazard-aware finite-horizon memory retention",
            "route": "reserve",
            "novelty_scope": "new concrete lifetime model for exact-epoch payload retention",
            "status": "derived_numerical_prototype_not_fitted",
        },
        "numerically_checked",
        D / "C10_HAZARD153.json",
    )
h = read(H.PATH)
assert len(h["candidates"]) == 20 and len(h["stage_history"]) == 20
assert len(h["components"]) == 3848
assert all(
    h["candidates"][k]["log_priority"] == v["log_priority"]
    for k, v in before["candidates"].items()
)
assert h["components"] == before["components"]
assert len([v for v in h["evidence"].values() if v["kind"] == "empirical"]) == 6
assert abs(sum(v["proposal_weight"] for v in h["candidates"].values()) - 1) < 1e-12
assert all(v["proposal_weight"] >= 0.2 / 20 for v in h["candidates"].values())

registry = read(D / "RESURRECTION153.json")
assert len(registry["candidates"]) == 1011
implemented = {
    "N153-R03",
    "N153-R04",
    "N153-R08",
    "N153-C01",
    "N153-C02",
    "N153-C04",
    "N153-C05",
}
prototypes = {"N153-C09", "N153-C10"}
mutation = []
for ident, c in h["candidates"].items():
    status = (
        "implemented_concept_in_declared_bundle"
        if ident in implemented
        else "mathematical_executable_prototype_not_deployed"
        if ident in prototypes
        else "derived_or_numerically_checked_reserve_not_deployed"
    )
    mutation.append(
        {
            "id": ident,
            "name": c["name"],
            "execution_status": status,
            "log_priority": c["log_priority"],
            "proposal_weight": c["proposal_weight"],
            "individual_component_causal_effect_isolated": False,
        }
    )
write(
    D / "MUTATION_EXECUTION153.json",
    {
        "schema": "origin153_final_mutation_execution/v1",
        "historical_registry_sha256": sha(D / "RESURRECTION153.json"),
        "historical_contextual_records": 1011,
        "new153candidates": mutation,
        "historical_whole_candidates_all_rerun": False,
        "historical_component_routes": 16,
        "all_historical_failures_preserved": True,
        "scope": "Every prior record has a provenance-preserving reuse route; actual execution is only the explicitly identified153bundle and mathematical prototypes.",
    },
)

families = ["chess", "go", "gomoku", "connect4", "hex", "tictactoe"]
names = {
    "chess": "체스·Chess960",
    "go": "바둑",
    "gomoku": "오목 계열",
    "connect4": "Connect Four",
    "hex": "Hex",
    "tictactoe": "Tic-tac-toe",
}
lf = repeated["pooled"]["L/F"]
rp = repeated["pooled"]["R/P"]
weight = results["native_games"]["weight"]
search = results["native_games"]["search"]
report = []
report.append(r"""# Quartz Origin153 — 요청 시 복원되는 탐색 메모리와 호출 예산 재투자

## 연구 결정

실제 관측한 탐색 가지를 원래 트리의 수명과 분리해 보관하고, 보통의 PUCT가 그 상태를 다시 요구할 때 전개를 재구성하는 메모리를 구현했다. 고정된 논리적 탐색량에서 기존 결과를 보존하는 계약, 절약한 신경망 호출을 재투자하는 계약, 그 교사 데이터로 실제 신경망을 학습하는 계약을 구분했다. 현재 근거는 선언된 패널에서의 비용 절감과 일부 학습 효과를 지지한다. 같은 전체 CPU 예산에서의 기력 향상과 새 패널 일반화는 다음 연구의 검증 대상이다.

기본 production 검색 설정은 유지한다. 코드·실험·수학적 예제의 완료와 성능 가설의 확정은 서로 다른 판정이다.
""")
report.append(
    f"세 측정 창을 합친 게임군 동일 가중 CPU 비율은 **L/F={lf['geometric_cpu_ratio']:.10f}**, **R/P={rp['geometric_cpu_ratio']:.10f}**다. 전자는 같은 논리적 탐색량의 비교, 후자는 같은 physical forward 상한의 비교다. 실제 모델 학습은 **184 fits × 48 SGD updates = 8,832 updates**이며 모든 모델에서 파라미터 변경을 확인했다.\n"
)
report.append(r"""## 원래 연구 동기와 drift watchdog

각 완료 단계의 `DRIFT153.jsonl`은 아래 세 역사적 원문 바이트, parent completion commit, 보호 파일과 변경 범위를 확인한다. 원래152작업트리의 미커밋 변경을 보존한 채 별도 completion branch로152의 C08–C10을 마무리했고,153은 그 확정 commit에서 분기했다.

| 역사적 기준 | 이번 연구에서 지킨 내용 |
|---|---|
| `7241ad0cfe1e92f28bd8cded5ad5f9fe7d4b4eab:docs/THESIS.md` | 루트 의사결정 손실의 감소를 전체 계산비용과 함께 평가한다. 특정 비율·패턴 자체를 목적함수로 승격하지 않는다. |
| `15f3a1986a00d548d3da56dab8233b336e931aee:docs/CONTROLLER_NOTES.md` | 무엇을 탐색할지 정하는 제어와 어떻게 병렬 실행할지를 구분한다. 이번 변경은 일반 PUCT와 규칙 구현을 유지한다. |
| `3bcaa435b6bdca2f821f8990230ea05ddf251a2f:docs/legacy/mcts_study/thermodynamic-mcts-research-proposal_1.md` | 정보론적·변분적 비유의 유효범위를 지킨다. CPU비용을 실제 에너지나 열역학적 온도와 동일시하지 않는다. |

원래의 NN 호출 절감 목표와 전체 CPU 절감은 별도 축으로 유지했다. 호출 절감만으로 속도 향상이나 학습 효과를 판정하지 않는다.

## 구현과 네 가지 비교군

| Arm | 메모리 | 비종료 상태의 정지 계약 |
|---|---|---|
| F: `fresh153` | 없음 | 논리적 simulation B회. 루트 포함 forward는 최대 B+1회. |
| L: `lazy153` | 정확한 demand journal | F와 같은 B회. evaluator가 실제 요청된 시점에만 호환 기록을 사용한다. |
| P: `physical153` | 없음 | 루트 포함 forward ≤ B, simulation ≤ 2B. |
| R: `reinvest153` | 정확한 demand journal | P와 동일한 두 상한. 절약한 forward 여유가 추가 simulation에 사용될 수 있다. |

범위는 B≥1인 직렬 결정론적 평가다. 종료 상태에서는 네 arm 모두 모델을 읽지 않고 작업량0을 반환한다. P도 종료 자식이나 TT hit에 의해 추가 simulation을 할 수 있으므로, P와 R에 동일한 2B 안전 상한을 적용했다. Parallel/batched 평가의 미완료 요청 예약은 별도 증명이 필요하다.

`src/mcts/memory153.rs`가 소유한 기록에는 정확한 origin/config, 전체 typed history, 플레이어·encoder/action 계약, 모델 바이트와 순서가 보존된 policy/value payload가 들어간다. Hash는 검색 색인이고, 실제 동등성은 전체 문맥과 바이트로 판단한다. 과거 N/W/M2, arena pointer, virtual loss를 새로운 트리로 가져오지 않는다. 동일 기록은 merge하고, 변경된 모델 epoch의 실제 재방문은 현재 모델의 새 평가와 별도 provenance branch를 만든다.

실제 evaluator 관측을 기록하므로 은퇴 시 트리 전체를 다시 순회하며 전개하는 BFS capture가 필요하지 않다. Header를 확인한 뒤 선택된 payload만 복사한다. STM/LTM은 하나의 payload 소유권과 두 시간척도 점수를 사용하고, 한 hit의 비용을 다른 hit에 다시 부과하지 않는다. 두 EMA 자체는152에서 계승한 요소다.

23개 native 설정에서 source tree 폐기 → 가지 제외 → 두 번째 tree 폐기 → 자연스러운 재방문과 복원 → 세 번째 tree 폐기를 실제로 검증했다. 복원 대상은 실제 관측한 전개 기록과 typed history에 한정한다. Go19의 첫 재방문은209번째 simulation이었다. 이 lifecycle 진단의 recall allowance는256이며, 성능 실험의 운영 기본값32와 구분한다. 운영 기록 상한128, charged store 상한2MiB, capture64, STM/LTM 각64라는 제한도 유지한다. 이는 transaction 이후의 소유 데이터 상한이며 일시적 RSS의 상한이 아니다.

## 이론에서 코드로 연결한 명제

### 고정된 논리적 trace의 보존

두 검색의 초기 상태·순서·PUCT·seed/random tape·평가 함수·새 통계가 같다고 하자. 보통의 평가 호출 위치에서만 정확히 같은 payload를 반환하고, miss나 bypass에서는 원래 evaluator를 실행한다. k번째 연산까지 동일하다면 다음 선택이 읽는 값과 순서가 같고, 동일한 평가값 뒤에 동일한 전개와 backup이 수행된다. 유한 연산 수에 대한 귀납법으로 fixed-logical trace와 teacher가 보존된다. 근사 유사도나 모델 이름만으로 hit를 허가하면 이 전제가 성립하지 않는다.

### 전체 비용과 손익분기점

공통 검색 비용을 S, 평가 요청 집합을 E, hit 집합을 H라고 하자. fresh forward 비용 f, hit serving 비용 r, query 비용 q, journal 비용 j, 추가 취득 비용 A와 유지·퇴거 비용 M을 중복 없이 나누면

\[
T_F-T_L=\sum_{e\in H}(f_e-r_e)-A-M-\sum_{e\in E}(q_e+j_e).
\]

각 비용은 CPU 시간 단위다. 과거 forward 실행시간은 현재 hit의 반사실적 비용에 대한 예측값이며, 전체 비용 절감을 직접 증명하지 않는다. 실제 판정은 native process CPU와 client CPU를 포함한 전체 수명 측정으로 한다. 단일 query의 이득은 조건부 joint expectation `E[hit·(f-r)|x]−q(x)`로 다루며, 부호가 있는 이득을 서로 무관한 주변확률의 곱으로 치환하지 않는다.

### 재투자의 유한 예산

한 simulation이 최대 한 번의 fresh forward만 수행하고 시작 전에 P<B, L<2B를 확인하면, 루트 비용을 포함해 P≤B, L≤2B가 유지된다. 이 계약은 종료와 bounded work를 보장한다. 더 많은 simulation의 기력 단조성이나 같은 CPU비용은 이 명제에서 나오지 않는다.

### 학습의 정확한 null control

F와 L의 teacher, 초기 파라미터·optimizer state·batch 순서·난수가 같고 update가 결정론적이면 모든 학습 iterate가 같다. 따라서 같은 logical budget에서 L이 더 좋은 teacher를 만든다는 가설은 이 구현 계약과 양립하지 않는다. 실제46개 F/L 모델 쌍이 바이트까지 일치했다. 긍정적 학습 효과는 P/R처럼 별도로 정의한 재투자 경로에서 측정했다.

추가 유도는 `THEORY153.md`, `THEORY_REVIEW153.md`, `theory_checks153.py`에 있다. Rent-or-buy bound는 고정 비용·무퇴거·불변 epoch에서만 적용하고, KL 기반 proposal bound는 gain 오차 상한을 전제로 한다. Residual importance audit는 고정 predictor와 양의 inclusion probability를 조건으로 unbiasedness와 분산식을 유도한다. 이들 조건부 결과를 일반적인 neural PUCT confidence bound로 바꾸지 않는다.
""")
report.append(r"""## 실제 연구 규모와 데이터 계약

| 항목 | 실제 수행 |
|---|---:|
| 게임 설정 / 게임군 | 23 / 6 |
| Teacher 검색 요청: warmup·공통 reference 포함 | 9,200 |
| 보존한 teacher target | 3,312 |
| 학습 | 184 fits, 각각48updates, 두 초기 seed |
| 실제 optimizer update | 8,832 |
| F/L 동일 teacher / 동일 최종 모델 | 736 target 쌍 / 46 model 쌍 |
| P/R 학습 모델의 byte alias | 0 / 46 쌍 |
| 실제 학습 모델로 검증한 epoch 교체 | 23 설정 |
| 전체 비용 측정 | 1,104 cells × 3 timing windows = 3,312 |
| F/L 동일 query 결과 | 2,898 쌍 |
| Native 대국 | 276: weight184, search92 |
| 외부 대국 시작 / 실행 경로 | 76 / 8 |
| 독립 감사에서 대조한 native 검색 응답 | 40,401 |

SmallNet은256입력,32hidden,게임별 policy와 value 출력이다. CPU Torch에서 SGD48updates, learning rate0.08, 두 초기 seed를 사용했다. Train32, calibration8, test8, play2 roots를 각 설정에 고정했고, held-out reference는 fresh153의128 simulation으로 만들었다. 패널은 과거 연구에서 이미 사용했으므로 새로운 blind benchmark나 out-of-distribution 검증이 아니다. 동일48optimizer updates와 동일 physical cap은 교사 생성까지 포함한 동일 CPU예산을 뜻하지 않는다.

실제153환경은 Python3.12.13, Torch2.11.0+cpu, NumPy2.5.5였고, 별도 OpenSpiel 환경은 Python3.12.3/OpenSpiel2.0.2였다. 실행한 버전과 파일 바이트를 보존하며 오래된 하드웨어 안내 문구로 실행환경을 추정하지 않는다.

## 결과: 게임군별 차이를 유지한다

아래 CPU비율은 각 게임군 안의 cell log-ratio를 평균하고 세 timing window를 동일 가중한 기하 비율이다. Loss 차이는 공통 held-out reference에서 P학습 모델의 손실에서 R학습 모델의 손실을 뺀 값이다. W/D/L/U는 R학습 모델의 실제 대국 승/무/패/미채점이다.

| 게임군 | L/F CPU | R/P CPU | Reference loss P−R | Weight W/D/L/U | 유한 completion 구간 |
|---|---:|---:|---:|---:|---:|
""")
for f in families:
    g = weight["families"][f]
    lo, hi = g["bounds"]
    report.append(
        f"| {names[f]} | {2 ** lf['families'][f]:.4f} | {2 ** rp['families'][f]:.4f} | {results['training']['family_mean_test_loss_P_minus_R'][f]:+.6f} | {g['W']}/{g['D']}/{g['L']}/{g['unknown']} | [{lo:+.4f}, {hi:+.4f}] |\n"
    )
report.append(
    f"\n공통 reference loss의 여섯 게임군 평균 차이는 **{results['training']['macro_family_test_loss_P_minus_R']:+.10f}**다. Weight 대국 전체는72W·3D·74L·35U이며, 게임군 동일 가중 completion 구간은 **[{weight['macro_completion_bounds'][0]:+.10f}, {weight['macro_completion_bounds'][1]:+.10f}]**다. 게임 수로 가중하면 **[{weight['raw']['bounds'][0]:+.10f}, {weight['raw']['bounds'][1]:+.10f}]**로 달라진다. 전자는 미채점 대국을 모두 불리하게 완성해도 이 고정된 여섯 게임군 평균이 양수임을 뜻하지만, 모집단 성능의 신뢰구간은 아니다.\n"
)
report.append(r"""
Search-only 대국은38W·0D·35L·19U, 게임군 completion 구간은[−0.1000,+0.1250]으로 우위를 확정하지 못한다. 반복 root8회 문맥의 canonical median forward ratio는L/F0.151515이고 CPU ratio는0.977798이었다. 약84.8%의 forward 감소와 약2.2%의 해당 CPU 감소는 다른 크기의 효과다. Canonical 비용 실험에서4,065개의 LTM promotion event가 발생했으며, 이는 서로 다른 기억 개수나 전체 비용의 인과적 절감량이 아니다.

오목은 reference loss가 낮아졌으나 이 대국 묶음에서는26W·38L이었다. Connect Four는 reference loss가 높아졌으나7W·1L이었다. 이 관측 때문에 reference imitation을 기력의 단조 proxy로 취급하지 않았다.

![Origin153 measured cost and learning outcomes](FIGURE153.png)

## 사용한 외부 엔진과 미채점 결과

| 경로 | 실제 대국 | W/D/L/U |
|---|---:|---:|
""")
for name, row in external["by_engine"].items():
    report.append(
        f"| {name} | {row['N']} | {row['W']}/{row['D']}/{row['L']}/{row['unscored']} |\n"
    )
report.append(r"""
총2W·0D·58L·16U였다. Physical와 reinvest는 각각38대국에서1W·29L·8U로 같았다. GNU Go12건의 ply censor와 MoHex4건의 실행 실패를 미채점으로 남겼다. NN7/Rapfi NNUE policy-only 경로의42외부 착수는 engine search와 구분했다. 실제 engine search는1,648회였고, 두 승리는 실제 opponent search 이후의 OpenSpiel 대국이었다.

Korean Go와 GNU Go의 규칙 동등성, Omok/Caro와 Rapfi의 규칙 계약이 확정되지 않은 경로는 명시적으로 blocked다. Gomoku7은 native win4와 Rapfi win5가 달라 별도 NN7 경로를 사용했다. 23개 native 설정 모두에는 실제 학습된 SmallNet 모델이 있다. 발견된14개 registry named entries와 별도로 선정한 RapfiAVX2를 포함한15필수 입력을 보존했다. 추가 NN7 checkpoint와 미선정 Rapfi ISA/OS 변형은 backup-only이며 실행한 경로에 합산하지 않는다.

## 신경과학·인지과학 원전의 적용 범위

| 원전의 구성 | 이번에 연결한 내용 | 현재 상태 |
|---|---|---|
| CTM의 neuron temporal processing와 synchronization | 순서가 있는 사건의 lag correlation을 recall-payoff routing feature로 사용한다는 후보 | 수학적 후보. CTM network의 재현·학습 성과를 주장하지 않음. |
| CMM의 persistent LTM과 변환 후 소비되는 STM view | 정확한 상태 payload와 controller summary의 역할을 분리하고, retained/consumed read를 별도 실험 대상으로 정의 | 소유형 STM/LTM은 실행됨. CMM Transformer/matrix architecture 자체는 reserve. |
| Plastic CTM의 episode 내부 fast state | zero/frozen/shuffled fast-state controls와 fixed-logical null theorem을 결합 | C08의 검증 계약. 현재 model architecture는 SmallNet. |
| Eligibility traces와 여러 시간척도의 기억 | 사건 시각에 따른 정확한 exponential decay, 기존 두 EMA의 비용 귀속 개선 | 실제 두 EMA retention과 별도의 event-time prototype/derived reserve를 구분. |
| Need × gain의 normative replay | 이득·재사용 확률·검색 및 유지비용을 함께 가격화 | 정확한 retrieval 구현과 비용 측정을 추가. 원전의 normative 식이 빠른 색인을 자동 제공한다고 보지 않음. |

Sakana CMM은 실제2026논문이며 그 정체를 추정해서 붙이지 않았다. CTM은 자체적으로 spiking neural network라는 뜻이 아니다. 현재 결과는 작은 정책·가치망의 실제 학습 연구이며, 완전한 CTM/SNN 기반 metacontroller의 훈련 결과로 확대하지 않는다.

## 후보 복원과 MathHarness의 실제 변경

역사적60registry에서991canonical context records와152의20records를 보존해 **1,011개**를 구성했다. Literal ID335개를 문맥 없이 합치지 않았고,134prior namespaces와89개 부정적 문맥 기록을 유지했다. 각 기록은16component reuse routes 가운데 하나에 연결된다. 이것은1,011개 전체 시스템을 새로 실행했다는 뜻이 아니다. 실제 실행 범위는 `MUTATION_EXECUTION153.json`에 분리했다.

| 단계 | 새 이론 구성 R | 코딩 단계에서 추가한 구성 C |
|---|---|---|
| 01 | Rent-then-retain과 ghost admission | 보통 evaluator 요청 시 전개 재구성 |
| 02 | CMM retained/consumed read 비교 | Payload 복사 전 borrowed header 검사 |
| 03 | TT·난수·순서의 pathwise coupling | Joint signed retrieval gain gate |
| 04 | Hit별 중복 없는 비용 귀속 | BFS capture 대신 실제 관측 journal |
| 05 | 오차를 포함한 KL proposal gain bound | 실제 재방문에서 모델 epoch branching |
| 06 | Residual-corrected omitted-node audit | Event-time exponential semigroup |
| 07 | 유지비용 potential과 compaction | Bounded-noise promotion/demotion hysteresis |
| 08 | 종료 기회를 맞춘 physical comparator | Plastic routing의 pathwise causal controls |
| 09 | Byte-time 가격과 독립 hard cap | Equal-family objective를 지키는 비용·분산 기반 stratified allocation |
| 10 | Directed lag synchronization | Epoch hazard를 포함한 finite-horizon retention |

새 구성의 novelty는 이전 canonical records와 이번 적용 문맥을 기준으로 한 것이다. 고전 정리의 발명을 주장하지 않는다. C09/C10은 실행 가능한 수학적 prototype이며 production controller에 들어가지 않았다. 미구현 reserve에는 성능 credit을 주지 않았다.

실제153원자료에서6개 empirical entry,3,848context-trial component를 적립했다. CostL/F와 CostR/P, training proxy, weight games, search games, external diagnostics를 다른 context로 잠근다. Semantic trial ID, rawSHA, plan/binary/panel/scoring identity와 before/after priority를 보존한다. 같은 기록을 다시 포맷하거나 읽어도 새 sample이나 새 credit이 생기지 않는다.
""")
report.append(
    f"\nDemand bundle `N153-C01`의 log-priority 증가량은 **{h['candidates']['N153-C01']['log_priority']:+.12f}**, reinvestment `N153-R08`은 **{h['candidates']['N153-R08']['log_priority']:+.12f}**다. 최종20후보의 proposal weight는 각각 **{h['candidates']['N153-C01']['proposal_weight']:.12f}**, **{h['candidates']['N153-R08']['proposal_weight']:.12f}**이며 나머지도 양의 탐색 확률을 유지한다. 이것은 posterior 성공확률이 아니다. 기준 loss 개선은0점, cost 계수0.25는 명시적 탐색 우선순위 휴리스틱이며 자동 deployment 결정으로 쓰지 않았다.\n"
)
report.append(r"""
## 검증과 실패 보존

Native 관련21tests와 release build, C06의127Python tests, 변경된 harness의6focused tests,23lane lifecycle과6family smoke를 실제 실행했다. 독립 검토는 raw response40,401개, 실제 float32 parameter 차이, 모든 계획 셀, 예산, 종료 상태, 외부 실패 제외, 반복 cost 산술과 empirical ledger를 대조했다. `AUDIT153_FINAL_02.json`은8개 검증된 선행 section과 수정된 provenance resolver의 집중 재검사를 exact source/input identity로 결합한 PASS_SCOPED다. 선행 FAIL 보고서도 남아 있다.

| 발견 | 분류와 처리 |
|---|---|
| Go19 첫 재방문209회, 진단 recall allowance128회 | 실제 구조 손상이 아닌 진단 예산 불일치. 진단만256으로 맞추고 운영32/공개128상한 유지. |
| Chess wake 마지막 visit2를 first-touch visit1과 혼동 | 통합 검사 오류. 첫 touch는 native가1을 강제하고, 최종 visit은1이상일 수 있음을 반영. |
| Standalone152test를 pytest로 import | Fixture 초기화 누락에 의한 orchestration 오류. 생긴7개 옛 raw log를153에 먼저 보존하고152C10CAS에서 원본을 정확히 복구. |
| 외부 release의 code_head alias 누락 | 대국 시작 전 metadata rejection. 실제 검증 commit을 기록한 뒤 실행. |
| Search context에 fitted collection hash 사용 | 적립 전 실제 frozen-model map으로 분리. 과학 데이터와 점수 규칙은 불변. |
| 감사기가 보존된 구버전 rules의 별도 경로를 찾지 못함 | Auditor resolver 오류. Archive exactSHA를 검증하고 재검사; 최초 FAIL과 source 보존. |
| Matplotlib SVG의 path trailing spaces | C09게시 전 formatting gate. 원본SVG 보존, XML path token과 PNG byte 동일성을 확인한 뒤 줄 끝 공백만 정규화. |
| MoHex4건 nonzero 종료 | 실행환경/engine 실패로 미채점. Quartz 패배나 승리로 바꾸지 않음. |

이론식의 조건, 구현의 계약, 실제 측정값, 수학적 예제와 실행환경 실패를 서로 대신하는 근거로 사용하지 않았다.

## 보존·게시·복원

각 단계는 역사 anchor 및 parent 불변성 확인, Git commit, standalone BASE와 누적delta bundle 검증, raw CAS 백업, remote HEAD 대조를 거친다. 그 다음에만 대체된 같은 cycle의 bundle을 삭제한다. 현재와 모든 과거 manifest의 CAS 참조 union은 각 checkpoint에서 실제 바이트 해시로 검증한다. 서로 다른 raw version, model, failure evidence와 단계 manifest는 유지한다.

외부 자산 snapshot은141source paths/139unique objects/325,251,126bytes이고 원본 mode와 symlink provenance를 포함한다. 최종 복원기는 backup 내부 bootstrap으로 실행하며 살아 있는 원 repo/model 경로를 읽지 않는다. Git HEAD/tree, current/historical CAS, 복원한 RUN file mode, 자산 mirror를 확인하고 복사한 binary와 실제 R model로 terminal 및 physical B=4 검색을 실행하도록 구성돼 있다.

정확한 최종 target을 지목하는 `READBACK-C10.json`은 이 commit 이후 실행 결과로 생성된다. 완전한 OS/venv 이미지, 재배치한 외부 engine들의 재실행, Dropbox 원격 cloud sync는 이 복원 계약의 인증 범위가 아니다. 전체 학습을 복원 공간에서 다시 수행했다고 주장하지 않는다.

## 다음 연구의 선택

다음 Origin154의 주 목표는 **교사 생성까지 포함한 전체 CPU 비용과 루트 의사결정 효용의 관계를 고정하고, 새로운 패널에서 학습 효과를 확인하는 것**이다. 먼저 Gomoku의 reference-loss/대국 역전과 기존 query overhead를 겨냥한다. 그 다음 저비용 header admission과 game-conditional gain prediction을 넣고, plastic/temporal feature가 필요하면 zero/frozen/shuffled control로 그 기여를 구분한다. 구체적인 범위·실행 순서·중단 조건은 `NEXT153.md`에 있다.

## 주요 원전과 산출물

- [Hay et al., Selecting Computations: Theory and Applications](https://proceedings.mlr.press/r10/hay12a.html): 최종 선택 개선과 계산비용의 metalevel 목적.
- [Coquelin and Munos, Bandit Algorithms for Tree Search](https://chercheurs.lille.inria.fr/munos/papers/files/RR-6141.pdf): tree 내부의 비정상 return과 가정 의존적인 bandit bound.
- [Schaul et al., Prioritized Experience Replay](https://arxiv.org/html/1511.05952v4): prioritization과 importance correction의 원전.
- [Mattar and Daw, Prioritized memory access explains planning and hippocampal replay](https://www.princeton.edu/~ndaw/md18.pdf): need/gain 기반 normative replay.
- [Sakana CTM](https://pub.sakana.ai/ctm/), [CMM](https://pub.sakana.ai/cmm/), [CMM paper](https://arxiv.org/abs/2610.07907), [Plastic RNN/CTM code](https://github.com/SakanaAI/plastic-rnns).
- [Bellec et al., e-prop](https://www.nature.com/articles/s41467-020-17236-y), [Miconi et al., differentiable plasticity](https://proceedings.mlr.press/v80/miconi18a.html), [Kaplanis et al., complex synapses](https://proceedings.mlr.press/v80/kaplanis18a.html).
- Theory: `THEORY153.md`, `THEORY_FREEZE153.json`, `THEORY_REVIEW153.md`, `EQUATION_CODE_MAP153.json`.
- Data contracts/results: `PLAN153.json`, `NUMERICS153.md`, `RESULTS153.json`, `REPRO_PLAN153.json`, `REPRO_RESULTS153.json`, `EXTERNAL_RESULTS153.json`.
- Learning/allocation: `research153.py`, `harness153.py`, `allocate153.py`, `ALLOCATION153.json`, `MATHHARNESS153.json`, `RESURRECTION153.json`.
- Independent audit: `AUDIT153_FINAL_01.json`, `AUDIT153_FINAL_02.json`, `audit153.py`.
- Recovery: `common153.py`, `restore153.py`, `ASSET_BACKUP153.json`, `RESTORE_REVIEW153.md`.
""")
(D / "REPORT153.md").write_text("\n".join(report))

next_text = r"""# Origin154로 이어갈 범위

## 선택한 질문

153의 demand memory와 재투자가 교사 생성·client/native work까지 포함한 계산비용에 비해 실제 의사결정과 학습을 개선하는가? 새 held-out panel에서 확인한다. 153의 frozen data/driver는 수정하지 않고 다음 cycle에서 독립된 계획과 output namespace를 사용한다.

## 세 가지 실행 우선순위

1. **전체 CPU–의사결정 효용 비교.** P/R의 동일 forward cap은 같아도 평균CPU는 같지 않았다. Calibration에서 비용 예산 또는 미리 선언한 cap curve를 정하고 test에서 그대로 사용한다. Warmup, source acquisition, lookup/capture/retention, reference generation, training cost를 각각 보존한다. Primary endpoint는 actual terminal utility 또는 적절한 정확/강한 reference에 대한 decision regret로 둔다. Budget overrun과 censor를 숨기지 않는다.

2. **Gomoku의 교사 손실–대국 불일치.** 더 작은 cross-entropy가 기력으로 연결되지 않은 관측을 우선 반례로 사용한다. 합법적 action map, tactical action gap, teacher concentration, value error를 분리해 correction target을 만든다. Connect Four의 반대 사례와 나머지 게임군도 같은 split 계약으로 유지한다. Pons/OpenSpiel의 정확한 reference와 Rapfi 등 근사적 강한 reference를 구분한다. 새로운 opening/trajectory components를 사용하고 데이터·모델 selection leakage를 막는다.

3. **가격을 포함한 header admission과 작은 recall controller.** 152의 좋은 ownership/history/byte-cap 요소와153의 demand journal을 유지한다. C03의 joint signed gain gate, R01의 ghost/rent admission, C07의 hysteresis, C10의 epoch hazard를 순서대로 검토한다. 실제 hit/miss와 totalCPU label로 작은 공통 controller를 학습하며, 공유 parameter space가 정해지면 C09의 비용·분산 기반 stratified prototype을 적용한다. 추정비용을 포함하고, 적응하지 않는 단순 gate를 기준선으로 남긴다.

## 뇌 모형 아이디어의 투입 조건

CTM의 directed-lag feature나 plastic fast state는 위의 저비용 controller와 비교할 구체적 가설로 넣는다. Exact history/model payload를 바꾸지 않고 routing만 조절한다. Zero/frozen/shuffled controls와 같은 resource estimator를 사용한다. CMM 전체 Transformer, SNN 또는 큰 외부 모델을 넣으려면 별도 학습비용·inference budget·batch reservation 계약을 먼저 정한다. 이름을 바꾸는 것만으로 새 메커니즘을 주장하지 않는다.

## 다음 cycle의 단계와 종료 조건

이론R01–R10에서 목표·단위·state identity·failure boundary를 먼저 고정하고, 조건부 gain/cost 명제와 반례를 실제 계산으로 연결한다. 코드C01–C10에서는 executable contract, native implementation, 실제 학습·대국, full-cost 반복, 독립 대조, standalone restore까지 같은 순서를 따른다. 단계별 새 후보를 포함하되 미구현 reserve와 실행된 mutation을 분리하고 매 단계 backup/publish 후 검증된 중복 bundle만 정리한다.

기본 설정 승격은 새 패널에서의 비용–효용 비교와 게임군별 허용 손실 기준을 미리 정한 뒤 판단한다. 기존153의 유한 completion bounds를 confidence interval로 바꾸거나 반복 timing을 새로운 대국 표본으로 셈하지 않는다. 학습 proxy와 actual utility가 계속 갈리면 proxy에 성능 credit을 주지 않고 decision-aware target 연구로 수렴한다. MoHex의 종료 실패는 별도 engine/runtime 문제로 먼저 고친 뒤 해당 경로의 승점을 사용한다.

이번153에서 추가 cycle을 임의로 시작하지 않는다. 다음154가 해결해야 할 우선 질문과 보존할 code/data boundary를 여기서 확정한다.
"""
(D / "NEXT153.md").write_text(next_text)

write(
    D / "FINAL_STATUS153.json",
    {
        "schema": "origin153_bounded_research_status/v1",
        "research_calculations": "complete",
        "parent_completion": BASE,
        "branch": BR,
        "binary_sha256": results["binary_sha256"],
        "plan_sha256": results["plan_sha256"],
        "theory_stages": 10,
        "coding_candidate_artifacts": 10,
        "new_candidates": 20,
        "historical_contextual_records": 1011,
        "native_tests_at_release": 21,
        "python_tests_C06": 127,
        "later_harness_focused_tests": 6,
        "actual_fits": 184,
        "actual_updates": 8832,
        "native_games": 276,
        "external_games_started": 76,
        "external_routes": 8,
        "timing_cells": 3312,
        "independently_validated_native_search_responses": audit[
            "validated_native_search_responses_in_predecessor"
        ],
        "independent_review_status": audit["status"],
        "independent_review_sha256": sha(D / "AUDIT153_FINAL_02.json"),
        "empirical_entries": 6,
        "context_trial_components": 3848,
        "candidate_weights": {
            k: v["proposal_weight"] for k, v in h["candidates"].items()
        },
        "candidate_priorities": {
            k: v["log_priority"] for k, v in h["candidates"].items()
        },
        "production_default": "unchanged",
        "unresolved": [
            "equal-full-CPU playing or learning advantage",
            "fresh-panel generalization",
            "causal benefit of full CTM/plasticCTM/SNN controller",
            "external MoHex process stability",
        ],
        "closure": "C10 checkpoint and backup-only restore write their receipts after this immutable content is committed; see MANIFEST-C10 and READBACK-C10",
        "created_utc": datetime.datetime.now(datetime.timezone.utc).isoformat(),
    },
)
print(
    "FINAL_ARTIFACTS153",
    json.dumps(
        {
            "candidates": len(h["candidates"]),
            "components": len(h["components"]),
            "report_bytes": (D / "REPORT153.md").stat().st_size,
            "priority": {
                k: h["candidates"][k]["log_priority"] for k in ("N153-C01", "N153-R08")
            },
            "weights": {
                k: h["candidates"][k]["proposal_weight"]
                for k in ("N153-C01", "N153-R08")
            },
        }
    ),
    flush=True,
)
