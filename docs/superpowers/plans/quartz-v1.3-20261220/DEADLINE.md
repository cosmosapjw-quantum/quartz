# 요청 지연의 원인 분리와 마감 처리

기준은 `2cf67f9b`의 Linux 서버, API 1.1, Combo171·Gen2-174와 대응 LOFGO observer다. 대상은 `bin_io_fast_unix:`의 P8 요청이다. `budget_scope=request, budget_us=8000, budget_reserve_us=1250, hard_budget=true, require_evaluator=true`를 고정한다. 다른 전송 방식이나 부하에 대한 인증은 별도다. 아래 변경은 v1.3 구현 계획이며 확증 판정은 [ARENA.md](ARENA.md)를 따른다.

## 1. 재현과 계측

v1.2의 C08 공유 부하 기록에서 Gen2 4,500건 중 33건이 12 ms를 넘었고 25건은 초기 평가 구간이 RTT의 절반 이상이었다. `C08/raw/d174b/trial.a5LZ1tqE/2026121508-request.jsonl.gz`의 `i=6, gomoku15_omok, cand` 요청은 RTT 1,620.660 ms 중 1,619.628 ms가 이 구간이었다. v1.1에도 긴 지연이 있었다. 우선 원자료를 다시 집계하고 해당 입력·모델·캐시 전사·부하 기록을 복구한다. 복구할 수 없는 조건을 명시한다. 동일 지연의 원인을 재현했다는 판정은 원인별 개입 실험까지 유보한다.

| 기준 코드 | 추가할 관측과 주의점 |
|---|---|
| `tools/quartz174/parity.py` · `PersistentServer174.send` | 요청 직렬화 후 stdin 쓰기 직전부터 응답 한 줄 수신까지의 RTT를 유지한다. JSON 변환 포함 시간, 예정 송신과 실제 송신 차이도 별도 기록한다. stderr를 계속 배출하고 외부 watchdog으로 write·read·종료 대기를 제한한다. |
| `src/mcts_server.rs` · `t_recv110`, `RequestTiming110::resolve`, 응답 및 stdout flush | 요청 한 줄 수신 직후, 파싱·국면 구성 후, 탐색 입출구, 다음 상태 적용, 직렬화 및 flush 완료를 찍는다. 기존 `request_wall_ms`는 최종 JSON 직렬화와 flush 이전까지다. |
| `src/mcts/coevol166.rs` · `ServerProdRuntime174::run_server_move`, `run_coevol_search_ex_vclock` | 강제수·즉승, observer 초기화, 초기 평가, 첫 블록, 이후 블록별 평가, 최종 veto·수 선택을 분리한다. `query_seq`는 프로세스 로컬이다. |
| 같은 파일의 `BatchedGpuEval::eval_state_batch` | `pipe_arc.lock()` 대기는 현재 `CallTiming170.total_ns`에서 빠진다. 대기 전부터 재고 hit·miss, 키 구성, 직렬화, 쓰기, 첫 바이트·프레임 완료, 검증, cache commit, skip·실패를 포함한다. |
| `tools/quartz174/worker174.py` · `SocketGpuServer174._loop` | select 복귀, 첫 recv, 프레임 완성, pending, dispatch, parse, pack, 결과 분할, 실제 encode 전후와 송신 완료를 분리한다. 현재 queue는 프레임 완성 이후만 잡고 `t_enc_mid`는 실제 인코딩 전에 찍힌다. |
| `docs/research/quartz_origin170_latency_20261213/worker170.py` · `Worker170.run_rows`, `GraphTier.run_slice` | 역사 파일은 유지하고 새 worker 어댑터에 계측한다. 현행 `gpu_ns`에는 replay와 blocking D2H 대기가 섞인다. 실제 stream의 H2D·graph·D2H 경계에 CUDA event를 기록해 완료 후 비동기 수거한다. 호스트 대기와 장치 시간을 분리한다. |

새 추적 키는 `(run, process_epoch, connection_epoch, qid, call_seq, phase)`다. 실제 batch ID와 slice 범위, 모델 SHA, lane, 블록, 전송 바이트, 캐시 상태를 연결한다. 동일 Linux 호스트의 공통 단조시계를 양쪽에서 검증하고 단위는 ns로 통일한다. Rust Instant 원점과 Python 시각을 직접 빼지 않는다. 32비트 worker trailer는 포화되므로 원시 로그는 64비트다. 동시 구간은 중복 합산하지 않고 batch 전체 시간을 요청 수만큼 GPU 소비량으로 복제하지 않는다. 지연의 중첩 구간, 잔차, join 누락률을 남긴다.

## 2. 개입과 수정 순서

1. 동일 입력을 고정하고 기존 실측, 기록 응답을 돌려주는 Unix worker, 실제 CUDA worker를 교대한다. CPU 경쟁만, GPU 경쟁만, 둘을 합친 부하, 느린 읽기 클라이언트를 분리한다. peer가 동시에 몰릴 때와 직렬 호출을 대조한다. 한 요인씩 제거한 효과와 반복 블록 변동을 보고한다. 지연이 worker 수신 전이면 호스트 스케줄링, GIL, 소켓 대기와 이전 batch의 잔여 서비스부터 조사한다.
2. `prefetch_stage0_prod`는 합법수 11개 이하에서 root와 자식 일괄 평가, 그 외에는 root 후 선택적 Tier-12 호출을 한다. 두 경로의 최초 송수신 전부터 마감을 전달한다. `prefetch_prior_aligned_stage0`, Fixed의 `prefetch_frontier`, 후속 `prefetch_uncached_pv_frontier`·`prefetch_ranked_frontier`도 빠짐없이 점검한다. root 우선 분리와 일괄 호출의 추가 왕복 비용을 비교한다.
3. P8에서 절대 작업 기한은 요청 수신 기준 6,750 μs, 목표 반환 시각은 8,000 μs다. reserve를 두 번 빼지 않는다. `D_call = D_work − H_remaining`으로 남은 필수 CPU 작업을 확보하고 추정 서비스 비용이 잔여 시간 이내일 때만 선택적 호출을 허용한다. H와 서비스 추정은 사전 분리한 개발 자료의 남은 작업별 조건부 상단 분위수로 산정한다. 입력은 batch 크기·queue·cache·필수 블록 잔량이며 게임 ID별 계수는 두지 않는다. 시간 초과 표본은 검열로 기록하고 완료 표본만으로 추정하지 않는다. 불확실하면 부가 호출을 생략한다. 기존 EMA·무조건 생략과 대조한다. 확률적 추정은 기한 보장이 아니다.
4. 요청 scope의 50 μs 하한과 필수 첫 블록은 API 1.1 계약이다. 과소예산에서 상한을 지켰다고 보고하지 않는다. `block0_overrun`, 탐색·요청 miss, 외부 RTT를 모두 보존한다. 기본 search, reserve 기본값 600 μs, 가상 시계의 결정성도 유지한다. 강제수와 즉승의 기존 단축 처리를 별도 센다.

## 3. 전송 무결성과 복구

- 현행 `QZ170B01/R01`에는 요청 ID가 없다. 호환 프레임은 연결별 동시 1건으로 제한하고 시간 초과·부분 프레임·비정상 종료 즉시 reader·writer 복제본과 버퍼 전체를 폐기한다. v1.3 인증 경로에서는 hello로 새 프레임을 협상하고 양방향에 세대·호출 ID·입력 순서 식별값을 넣는다. 구형 조합은 호환 시험으로 분류한다. 협상 실패를 조용히 낮은 버전으로 처리하지 않는다.
- lock, connect, hello, 쓰기, 부분 읽기마다 같은 절대 기한까지의 잔여 시간을 재계산한다. 단일 read timeout은 저속 분할 수신을 막지 못한다. 오류 경로에서 `GpuPipeInner::drop`의 quit 전송·자식 wait 또는 무한 재연결로 대기하지 않는다. worker의 blocking `sendall`은 peer별 제한된 송신 버퍼와 쓰기 가능 이벤트로 교체한다. 느린 peer가 다른 peer를 멈추지 않게 한다.
- 모델 SHA·digest, lane, 요청 세대, 항목 수, 입력별 합법수 순서·길이, 값의 유한성, 확률 비음성·정규화를 전부 검증한 뒤 한 번에 commit한다. 기존 zip의 짧은 응답 허용이나 응답 digest에 맞춘 자동 변경을 차단한다. 늦은 결과가 cache·TT·observer·controller를 갱신하지 못하게 한다. 새 연결은 hello 및 가중치 재검증 뒤 사용한다.
- 유효 root가 있고 부가 평가만 늦으면 완료된 자료와 기존 CPU 탐색을 사용해 합법수를 반환한다. skip·late·drop과 실제 root 출처를 구분한다. 필수 root가 실패하면 명시적 오류를 반환하고 해당 대국을 실패로 계수한다. 정확한 캐시 적중과 기존 단축 처리 이외에 CPU만 거친 결과를 GPU 성공으로 기록하지 않는다. 클라이언트 stdout timeout 시 해당 서버 세션도 격리한다.

## 4. 반증 시험과 산출물

결정적 가짜 시계로 기한 직전·동일·직후를 검사한다. 실제 Unix 테스트에서 초기·후속 호출마다 12/100/1,620 ms 지연, 분할 수신, 읽지 않는 peer, EOF, 재연결 중 구 응답, 중복·역순 ID, 잘못된 모델·항목 수·NaN, 캐시 초기화 및 가중치 교체를 주입한다. 각 사고 후 서로 다른 정답을 가진 다음 요청을 정상 처리하고 격리된 새 프로세스의 기준 결과와 비교한다. stale commit, 잘못된 합법수, silent fallback, 무기한 대기, 누적 FD·worker 누수는 모두 허용하지 않는다. 예상 오류의 주입 시험은 정상 서비스 표본과 분리한다.

`tests/test_v13_deadline.py`와 Rust 회귀 시험을 먼저 실패시킨 뒤 수정한다. `trace.jsonl.zst`, `batch.jsonl.zst`, `join_audit.json`, `fault_matrix.json`, `latency_ablation.json`에 실행·빌드·입력 식별자와 결과를 남긴다. 진단 계측 on/off의 비용을 비교하고 최종 실측은 상세 로그를 끈 배포 후보에서 최소 상태 기록과 외부 RTT로 수행한다. p50/95/99/99.9·최대, 8/12/100 ms 초과, 필수 평가 실패, 부가 호출 생략, 실효 시뮬레이션 및 강도를 함께 보고한다. 원인 미분리·시간 개선·강도 보존의 판정을 각각 기록한다.
