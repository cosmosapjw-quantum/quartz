# Origin101 인계

전체 해석은 [REPORT101.md](REPORT101.md), 다음 구현 제안은 [NEXT101.md](NEXT101.md), 독립 심사는 [REVIEW_CODE101.md](REVIEW_CODE101.md)에 있다. 이 cycle은 R01–R10 뒤 C01–C10의 한 번의 실행이며 Origin102를 자동 시작하지 않는다.

## 완료된 계산과 상태

- 새 대국1296국,16767수,658826physical game evaluator calls. 실제 종결1283국, 체스96ply censor13국.
- 동결된 모델을 쓰는 native port와 H50 guard/readout 분리 API. Same-evaluator 비교와 원래 controller/evaluator 경계 유지.
- Serial2688timing queries,2568calls; matched signature 불일치0. Historical-active combined native CPU 약33–35% 감소. Screening 단독 효과는 head/workload별로 다름.
- MathHarness13token sum16384. 새 main/multi evidence ID 각1회 반영, timing에는 추가 strength credit0.
- C09 pass_scoped. 전체 CI는 Ruff failure이며 Rust/full smoke 성공과 구분. P2/A1·인간GM·uniformFP 보장은 아직 미완료.

## 실제 실행 entry point

모든 경로는 연결된 사용자 연구 환경의 절대 경로다. 기존 완료된 대국을 새 증거로 다시 세지 않는다.

- Main arena: NN환경의 arena101.py run. 실행 당시 C06 launch와 main freeze 168항목을 검사했다.
- Generic arena: OpenSpiel환경의 multi101.py run --workers 6. 14개 shard,44개 freeze항목. 종료 후 audit_multi101.py audit.
- Main raw audit: working directory를 /home/cosmosapjw/quantum/research/quartz_origin101_native_run_20261201로 두고, repo/docs/research/quartz_origin101_native_20261201/audit_main101.py를 절대 경로로 호출했다. Frozen audit의 Torch 가상 module metadata 문제 때문에 이 working directory 조건을 보존한다.
- Serial timing: timing_adapter101.py run을 사용했다. Frozen timing101.py를 단독으로 호출하면 full/compact path-field 정규화가 빠진다. Adapter는 원래 CPU/wall 측정 이후의 receipt 모양만 맞춘다.
- 최종 검증: C10 게시 뒤 finalize101.py를 실행한다. 20개의 historical stage evidence/weight hash, source/model/engine freeze, 실제 game/timing counts, once-only weight IDs, remote HEAD, 최신 bundle과 data bytes를 확인한다.

## 보존 위치

Repo: /home/cosmosapjw/quantum/research/quartz_multigame_decomp_20261130

Run/raw: /home/cosmosapjw/quantum/research/quartz_origin101_native_run_20261201

Backup: /home/cosmosapjw/Dropbox/personal_projects/quartz_origin101_native_backups

최종 단계가 자신의 commit SHA를 미리 포함할 수 없으므로, 게시 이후의 FINAL_VERIFICATION101.json 및 FINAL_EXECUTION101.json은 RUN/backup에 둔다. Git에 있는 FINAL_EXPECTATIONS101.json과 finalize101.py가 검증 항목을 고정한다. 로컬 backup bytes와 Git remote를 검증하며 Dropbox cloud sync는 검증 범위에 포함하지 않는다.

## 다음의 최소 구현 순서

1. 실제 두 root edge를 관측하는 pair-query 정보행동과 사전 정의한 NN strata를 구현한다.
2. 동일 NN의 baseline MCTS를 상대하는 단계별 prediction-error/joint ablation을 수행한다.
3. H50 guard·receipt 공통 계산을 줄이고 같은 상태에서 physical calls와 CPU를 함께 측정한다.
4. 다음 Go9 계획은 처음부터 family shard를 더 작게 나눠 tail workload를 병렬화한다.

실패 후보·음의 결과·censor·모든 원래 목표는 보존한다. 정책별/게임별 proposal을 다음 연구의 prior로 사용하고 현재 지표를 일반 성능 보장으로 승격하지 않는다.
