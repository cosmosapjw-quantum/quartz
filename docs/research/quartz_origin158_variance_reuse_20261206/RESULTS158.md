# Quartz Origin158 — 실제 결과와 다음 연구 결정

2026-12-06 Asia/Seoul. 부모는 Origin157
`1675e0d1326eb7316f19efa40052017e042fbf47`이다. 이번 자료는 새로운158 실행이며,
157의 이전 결과를 새 바이너리의 결과로 이름만 바꾸지 않았다.
최종 단계·게시·복구 상태의 권위는 `STAGES158.jsonl`, 각 backup manifest,
`FINAL_ATTESTATION158.json` 및 최종 phase publication receipt다.

## 결정

**현재 adaptive CV를 성능 개선안으로 채택하지 않는다.** 현재-gradient snapshot
추정량, 실제 디지털 proposal 보정, fused refresh와 native 모델 연결은 유한한
검증 범위에서 실제 구현됐다. 그러나 fixed96 CPU 비용은 uniform4보다29.9806%
증가했고, CPU-threshold CE 및 실제 배포 root proxy는 악화됐다. 전체 신경망 J/F의
작은 평균 loss 개선 역시 여섯 family 모두 음수인 nonalias root proxy로 이어졌다.
이론 명제의 전제를 넓혀 이 결과를 성공으로 바꾸지 않는다.

| 소비자 | 실제 결과 | 판정 범위 |
|---|---:|---|
| Adaptive CV fixed96 | CPU saving −29.9806%; CE gain +0.000595492 | finite six-family panel |
| Adaptive CV 같은 요청 CPU threshold | CE gain −0.007359347 | actual CPU·update cap 별도 보존 |
| 학습 head의 native root 소비 | fixed −0.009971555; CPU −0.002180545 | named512 reference proxy |
| J/F 전체 신경망48-step | relative test-loss gain +0.0283161% | 8 lane 개선,13 악화,2 동일 |
| J/F 전체 신경망 root | nonalias gain −0.010168922 | 504쌍·21lane·6family 모두 음수 |
| 기존 same-F memory/fresh 대국 |139W/1D/128L/8censor | finite signed completion [0.0513889,0.1625] |
| 외부8경로76시도 |3W/65L/8CPUcensor | compute band3/outside63/oracle8/unknown2 |

자료: `HEAD_ANALYSIS158.json`, `HEAD_REPLAY158.json`,
`ENGINE_ANALYSIS_INPUTS158.json`, `FINAL_ENGINE_READBACK158.json`,
`C09_CLAIM_AUDIT158.json`. 기존 memory 검색의 양성 finite-panel 신호는 보존한다.
이를 새 CV/J 후보에 재배정하거나 모집단 신뢰구간으로 표현하지 않는다.
원래 Gomoku7 P2(실제 full-NN evaluation >=30% 절감과 원 비열등성)의 달성은
미해결이며 승격하지 않았다.

## 실제 계산 규모

- 23 native lane,6 family,1,150 fresh panel roots,3 initialization seeds.
- 2,944 teacher rows와 warm-up 포함6,624 paid teacher queries.
- Native Rust head3,312회; independent replay552 group·628,400 unique steps.
  최대 final-weight residual5.773159728050814e-15.
- Full-network207 fit×48SGD=9,936 update,207 native inference check.
- 학습 head276개 actual native model export/check와6,624 root query.
- 별도 full-network4,968 root query;184개의 실제512-step reference는 공유·1회 과금.
- Native552시도는533terminal/18plycensor/1Japanese cycle void로 닫힘.
- External19 route/lane pair,38 calibration probe,76시도; 실행 오류0.

FullNN root의29.91%, head root의32.32%는 tree iteration0이었다. 이는 fresh 또는
cached root value로 initialization/root decision을 한 paid observation이다.
모든 query를 다단계 planning으로 부르거나 새 NN forward로 세지 않는다.
결과를 본 뒤 이 범주를 제외하지 않았다.

## 이론에서 실제 코드로 연결된 부분

R01–R10은 비용/분산 epoch 교집합, legal-logit quotient, 조건부 CV 평균·분산,
floor-waterfill, covariance damping, 세-seed target 혼합, predictable stopping,
직접 policy/reference bound, compatible-prior scheduling, teacher/noise/rounding
RMS 경계를 순서대로 유도했다. Proof와 반례 및 실제 체크는 각 R 문서에 있다.

주요 실행 소스는 `native_head158/src/main.rs`, `head158.py`, `head_verify158.py`,
`head_deploy158.py`, `research158.py`, `fit158.py`, `external158.py`다.
각 C 단계에도 새 reserve 구성을 등록했다. C02–C10의 유한 prototype을 모두
production arm에서 성능 검증했다고 주장하지 않는다. Generic SVRG/SR/Poisson/
cross-fitting 등은 기존 이론이며 신규성은 조사한 Quartz 기록의 구체적 구성에 한정한다.

`ATTACHMENT_APPLICATION158.md`는 첨부 FRG/HoTT 원전의 관측 quotient,
finite-memory/closure 구분, target-affine transport와 자원 prefix를 실제 식과
cache identity/stop contract로 옮긴 대응을 기록한다. HoTT/FRG 자체를 속도 정리로
사용하지 않았다.

## MathHarness와 실패 보존

`harness158.py`와 두 consumer adapter는 비용·CE·fullNN loss·root proxy·strength를
분리한다. Compatible157 prior에 현재 증거를 적용하고20% uniform 탐색 floor를
유지한다. Snapshot의27whole-command CPU 합은1297.866970934초이며 nested clocks는
재가산하지 않는다. 하네스·복구 비용은 별도 receipt다.

38관측 사건은13 active admitted와25diagnostic이며, admitted는5positive,
7negative,1typed-void-zero다. Undefined void는 무승부가 아니고 모델 alias는
transfer gain이 아니다. C08 exact replay는 output byte와 최초 생성 비용을
보존하며 신규사건/credit0이었다. C09/C10의 roster 변경도 같은 scientific snapshot을
사용하고 새 사건을 재가산하지 않는다. 결과 파일과 실제 verification receipt가 권위다.

1,111개 과거 context의 원 payload와 failure를 모두 보존하고 mutation 경로를
연결했다. 이 작업은1,111개 알고리즘의 개별 재실행이나 전부의 개별 의미론 재심사가
아니다. 실제 신규 실행은 source-bound current consumer와20개의 새 후보에 대해
보고한 유한 검증 범위다.

## 다음 실행 항목

`refresh_work_frontier158.py`는 현재 결과를 소비하는 실행 가능한 정수 work planner다.
32행, 선택 batch1,96update에서 정확한 head-row work는96+31R이므로384보다 작으려면
refresh R<=9가 필요하다. 실제adaptive69궤적 중59개가 이 조건을 넘었다. 5,600정수
geometry 검산으로 planner를 확인했으며, max-age32 아래 cadence11–32를 산출한다.
이는 work 조건이며 variance·actual CPU·strength 조건은 별개다.

`NEXT159.md`에 다음 theory-first unit을 명시했다: 비용과 분산 조건을 함께 쓰는
refresh controller, uniform/CV 양쪽에 같은 active-action 최적화, paid short-horizon
teacher sensitivity, initialization 이후 실제 planning이 가능한 fresh budget panel.
현재158 panel을 사후 재조정하지 않는다. 세 역사 anchor와 ordinary interior PUCT,
원 P2 기준을 다음 loop에서도 그대로 유지한다.
