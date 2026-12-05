# Quartz Origin157 재개: 저장소·역사·실행환경 조사

조사일: 2026-12-06 Asia/Seoul. 조사자: 독립 read-only repo_audit agent. 원격 워크스테이션 파일·Git·프로세스 상태를 변경하지 않았으며, 이 메모만 공유 scratch에 작성했다. 학습·검색·대국을 새로 실행하지 않았다. 아래 Git 상태는 부모 agent의 이번 연구 변경 이전 최초 조사 시점이다.

## 1. 확인한 권위와 재개점

- 정본: `/home/cosmosapjw/Dropbox/personal_projects/quartz`.
- 최초 조사 HEAD: `fabe6098bac219c3242e4b915252bb8b1007ed64`, tree `ff4a17ba5160bfcbd024214cda38ab62b2587bf4`.
- branch: `maintenance/quartz-consolidated-20261205`; `git status --porcelain=v1 --branch`는 추적 branch 제목만 출력했다. worktree는 위 정본 하나였다.
- remote: `https://github.com/cosmosapjw-quantum/quartz.git`. 이 agent는 remote fetch/push를 실행하지 않았다.
- 원래 연구 C10: `7794851f8b747135a2d5d3a7f771c8c6d88030c2`. 뒤의 유지보수 commit들은 consolidation 도구와 원래 M46 payload를 보존했다.
- 다음 연구 사양: `docs/research/quartz_origin156_amortized_memory_20261205/NEXT157_SPEC.md`. 30,246 bytes, SHA256 `e760bf5b1a6f858671883c0fb60f5acdda55645aed27f2edc280ff821a5df106`.
- 첨부 FRG/HoTT source snapshot의 head와 위 live head가 일치한다.
- `AGENTS.md` 1,673 bytes, SHA256 `bde9151f6ffad6f19c1178cce0847af27e3e294b1c8e020f5cba1a5694bfe8f9`.
- `docs/THESIS.md` 9,428 bytes, SHA256 `02ffa31af60ecbb1fa46f8bfebe4590caa365aca22f3c3d17817017a8ef5cb8f`.

AGENTS는 `./venv/bin/python` 사용과 `quartz_idea_foundry_skeleton.zip` 및 `.patch` 보호를 요구한다. 실제 `venv` 경로는 consolidation 뒤 사라져 있다. 유효한 원래 interpreter를 다시 연결하거나 새 연구의 명시적 interpreter 계약으로 대체하는 최소 교정이 필요하다. AGENTS의 GPU/PyTorch hardware 단락은 현재 환경 근거로 사용할 수 없다.

## 2. 지금 사용할 수 있는 실행환경

실제 import로 확인했다.

| 항목 | 실제 확인값 |
|---|---|
| Interpreter | `/home/cosmosapjw/quantum/research/quartz_p2_env_20261201/bin/python` |
| CPython | 3.12.13 |
| Torch | `2.11.0+cpu` |
| NumPy | 2.5.5 |
| pytest | 설치됨 |
| `torch.version.cuda` | `None` |
| `torch.cuda.is_available()` | `False` |
| `nvidia-smi` | PATH에서 찾을 수 없음 |
| Native search/rule binary | `/home/cosmosapjw/quantum/research/quartz_current_data_20261205/data/mcts_demo156` |
| Native binary size | 24,940,520 bytes; executable |
| Current data root | `/home/cosmosapjw/quantum/research/quartz_current_data_20261205/data` |

Current data의 retained active payload는 142 files / 308,670,427 bytes이다. `RETENTION_RUNTIME156.json`은 Torch `2.11.0+cpu`를 요구한다. `/home/cosmosapjw/.venvs/htt_cosmo_20261015`에는 NumPy는 있으나 Torch가 없다. 새 환경을 만들 필요 없이 보존된 p2 환경을 사용할 수 있다.

### 올바른 relocation entry

`docs/research/quartz_consolidation_20261205/consolidation_runtime156.py:load_context(repo, data, output)`가 curated data의 실행 경로를 제공한다. 새 interpreter에서 다음 순서로 경로를 rebind한다.

1. `common156`을 먼저 import한다.
2. `common.D/ROOT/RUN`을 현재 repo/docs/data로, `common.PY`를 현재 interpreter로 바꾼다. 역사적 parent 경로는 현재 source/data의 provenance placeholder로만 연결한다.
3. `research156`을 import한다.
4. `learning152` helper의 ROOT/RUN/OUT/BINARY와 `Native.__init__` 기본 binary를 현재 경로로 연결한다.
5. 원래 `R.guard()`를 실행해 실제 source/input freeze를 확인한다.

`deployment156/launch.py`의 옛 절대 RUN 경로와 full original RUN 의존성을 직접 부활시키는 방식은 현재 재개 계약과 맞지 않는다. 해당 README는 export 당시 조건을 설명하는 역사적 문서이고, consolidation runtime이 이후 실행 경로다. `load_context` 자체는 output에 파일을 생성하지 않지만 후속 probe는 새 output을 사용해야 한다.

외부 엔진은 `asset_snapshot156.configured_protocols(root, data, output, ambient_python=...)` 및 `load_runtime_pyspiel(paths)`로 현재 byte copies를 사용한다. `external156.py`를 새 campaign에 재사용한다면 그 모듈의 `RUN/OUT/BIN/PANEL`과 native driver를 새 계약에 맞춰 연결해야 한다. 과거 원본 `common156.RUN`, parent checkout, engine 절대 경로들은 대부분 삭제됐다.

## 3. 전체 게임·엔진·모델 inventory

기준: `ENGINE_ROUTES154.json`, 현재 `NEXT157_DEPENDENCY_INDEX.json`, retained `ASSET_BACKUP154.json`, 실제 파일 stat/SHA, `operations156/post_cleanup_external/RUNTIME_PROBE156.json`.

Native lane은 23개, family는 여섯 개다.

- tic-tac-toe: `tictactoe`.
- chess: `chess`, `chess960`.
- Go: `go5_cn`; `go9_cn/jp/kr`, `go13_cn/jp/kr`, `go19_cn/jp/kr`.
- Gomoku 계열: `gomoku7`, `gomoku9`, `gomoku15_free/std/renju/omok/caro`, `rapfi15`.
- Connect Four: `gravity_connect4`.
- Hex: `hex5`.

외부 runtime root는 `/home/cosmosapjw/quantum/research/quartz_current_data_20261205/data/external_assets/runtime`이다. 아래 경로는 이 root 기준이다.

| Route | 사용 가능한 lane | 실제 retained input | 확인 범위 |
|---|---|---|---|
| Stockfish | chess, chess960 | `stockfish/stockfish` | 지금 process 시작 banner에서 Stockfish 16 확인; 현재 binary SHA 일치 |
| GNU Go | go5_cn; go9/13/19의 cn,jp | `gnugo/gnugo` | 지금 `--version`에서 3.8 확인; 현재 binary SHA 일치 |
| Rapfi search | gomoku9, gomoku15_free/std/renju, rapfi15 | `rapfi_search/pbrain-rapfi-linux-clang-avx2`, config와 freestyle/standard/Renju-black/Renju-white network | 250615 lineage; 현재 retained runtime SHA 전부 일치 |
| Pascal Pons | gravity_connect4 | `pons/c4solver`, `pons/7x6_small.book` | exact solver route; 현재 binary/book SHA 일치 |
| OpenSpiel | tictactoe | `open_spiel/venv/lib/python3.12/site-packages/pyspiel.so` | 2.0.2 wheel lineage의 copied extension; current ambient Python3.12 사용 |
| MoHex | hex5 | `mohex/mohex` 및 20여 pattern/data files | 과거153 SIGSEGV 뒤 ordinary UCT adapter 교정; 아래 actual retained probe로 최신 상태 판정 |
| NN7_X1_policy | gomoku7 | `nn7/NN7_X1.pt` | 원래 작은 NN의 policy inference; search engine으로 중복 계수하지 않음 |
| Rapfi_NNUE_policy | rapfi15 | `rapfi_nnue/pbrain-rapfi`, `mix9svqfreestyle_bsmix.bin.lz4` | Rapfi와 같은 lineage의 별도 policy protocol; 독립 engine family라고 세지 않음 |

**이번 조사에서 35 runtime files 전부를 SHA256과 size로 다시 확인했고 불일치는 0이었다.** Binary SHA는 다음과 같다.

- Stockfish: `00628bd9c9855c1b7ff93d7f8d51b413586cdc6336fe637f9a14a61531a05aca`.
- GNU Go: `ed73640a51fa6a1fc206eaf91aff8dc7421dfb85c1bb91b343d2f475a92e1e0a`.
- Pons: `fca2b665b1b3dbd88f2f50a7e0ba86fd8ae253f2861da1ad51cf110c69f741ed`.
- MoHex: `fbd353a300b31bb9da9f05f97099d60e0a201c648a9ad25bd475fc80db1c3f94`.
- Rapfi NNUE bridge: `bacbcfc90f6e4bfd0d9d035455afa3d6667ec32e7fd80cbc1d65a4001b30f64e`.
- OpenSpiel extension: `9a6da95b9c26f467b5240d42f89866dd0ae8865539d85fc38ebdaa8c113ef9b5`.
- NN7_X1: `08e179a2aef68675299498f1bb4a1a81bb400a59a4d490727a818bfc421063f0`.

Retained post-cleanup probe는 2026-12-05에 여덟 route / 아홉 decision을 실제 실행했고 모두 응답했다. MoHex는 두 failed-prefix regression fixtures에서 ordinary UCT를 완료하고 exit0을 기록했다. 이 probe의 SHA는 `e28b6405ce6910b9bbd781ef499d2047ac4f59e4ac00df2a9a9fb31445a01801`이다. 이번 agent는 version 확인 외 새 decision/game을 실행하지 않았다. 부모 campaign에서 새 roots로 다시 사용하면 새 실행 근거가 된다.

Korean Go 세 lane, Omok, Caro는 외부 엔진의 rule equivalence가 아직 정해지지 않았다. 일본식 Go/Renju로 이름만 바꿔 대체하면 안 된다. 해당 lane에도 native rules와 lane별 MLP가 있으므로 동일 evaluator F/M 비교와 소규모 학습 연구는 가능하다. Gomoku7 native win4와 Rapfi win5는 다르며 NN7_X1이 matching evaluator route다. OS/ISA별 Rapfi 배포물과 NN checkpoint seed 차이를 새 engine family로 계수하지 않는다.

모든 lane에는 frozen155 F와 epoch D model이 각각 보존돼 있다. 추가로 23 lane × 두 seed `{1565101,1565103}`의 최종 M student 46개가 repo `deployment156/models/{lane}/{seed}/M.bin`에 보존됐다. 합계 4,881,720 bytes. 이것은 실제 작은 모델을 사용하는 재개 입력이고 신규157 학습 결과와 구별된다.

## 4. 원래 동기와 drift watchdog

Git의 실제 anchor 연혁:

| Anchor | 역사적 의미 | 현재 연구가 보존할 내용 |
|---|---|---|
| `15f3a1986a00d548d3da56dab8233b336e931aee`, 2026-04-09 init | `docs/CONTROLLER_NOTES.md`: 무엇을 검색할지와 어떻게 병렬화할지 분리 | root decision shaping, adaptive stopping, measured parallel cost; interior baseline과 역할 구분 |
| `7241ad0cfe1e92f28bd8cded5ad5f9fe7d4b4eab`, 2026-07-10 | `docs/THESIS.md` framing 고정 | 동일 decision-loss / compute objective, 원래 P2 그대로 보존 |
| `3bcaa435b6bdca2f821f8990230ea05ddf251a2f`, 2026-07-12 | pre-Quartz intuition corpus Git 보존 | finite-sample uncertainty, information gain, overhead를 실제 계산식으로 연결 |
| `8b3cbaf0`, 2026-11-23 | game metareasoning/source-grounded mechanisms 보강 | cognitive signatures를 runtime target이나 성과 증명으로 바꾸지 않음 |

핵심 원래 목표는 `E[ΔR(B_t)|c] / cost(c)`, 즉 선택 손실 감소를 전체 계산비용으로 나누어 allocation과 stopping을 결정하는 것이다. Frozen THESIS는 네 가지 서로 다른 명제를 둔다.

1. **P1:** 하나의 governing objective에서 control을 유도한다. 후보의 수나 novelty 이름을 성과로 세지 않는다.
2. **P2:** Gomoku7 short budget에서 `nn_evals_per_move`를 30% 이상 줄이고 사전 등록한 paired noninferiority를 만족한다. CPU savings나 다른 family 평균으로 이 기준을 대체하지 않는다.
3. **P3:** human-GM 통계 signature는 원리에서 나온 예측이다. High-budget oracle VOC와 compute의 관계는 독립 평가량이어야 한다.
4. **P4:** hot-loop CPU budget, bounded allocation, 실제 lock/overhead는 구현 적합성 기준이다.

Origin157의 `M teacher → F student deployment`는 이 동기를 보존할 수 있다. 고비용 메모리 검색을 여러 배치에 재사용되는 교사 신호로 바꾸고, 교사·fit·export·deployment 비용을 합산하며 실제 학생 강도를 같은 F search에서 비교하기 때문이다. 성공하려면 새 root/seed의 실측이 필요하다. 온라인 M/F와 offline M-teacher/F-deployment는 서로 다른 소비자이므로 evidence context를 분리한다.

관측 finding → 영향 → 최소 교정:

- **N156 reserve가 실행 성과로 보일 위험:** 20개 새 후보 중 9개 empirical events만 실제 기록됐다. C1–C10 수학 reserve 상당수는 finite witness 수준이다. 이번157에서 실제 소비자가 연결되는 후보를 골라 코드와 raw 결과를 만들고, 다른 reserve는 기존 지위를 유지한다.
- **Original P2 대체 위험:** 다중 게임 average나 fit cost는 P2와 다르다. 새 results에 P2 상태를 별도로 남기고 Gomoku7 fixed evaluator/NI consumer를 추적한다.
- **Cognition 과장 위험:** normalized traces와 cached hidden은 완성된 CTM/CMM/brain architecture가 아니다. 각 recurrence의 입력·clock·loss·cost를 명시하면 충분하다.
- **Physics 가설 일괄 배제 위험:** 오래된 legacy의 규모 비유만으로 통계물리의 수학을 배제하지 않는다. 새로운 유도는 유한 상태공간과 실제 loss/cost에 매핑하고, 실험으로 결정한다.
- **Curated runtime drift:** 오래된 절대 source/run 경로는 재생성하지 않고 현재 scope-relative identity로 rebind한다. 모델 bytes와 game semantics는 보존한다.

## 5. 누적 evidence와 MathHarness 개선 위치

현재 `MATHHARNESS156.json`에는 20 current candidates, 9 empirical events, 1,560 context-qualified raw component atoms가 있다. 전체 mutation catalog는 1,091 contexts = 1,051 historical + 20 final155 + 20 current156이며 791 source payload objects를 보존한다. 이 수는 완성된 알고리즘 1,091개를 다시 실행했다는 뜻이 아니다. 일부 payload는 숫자 registry literal뿐이며 그 상태도 보존돼 있다.

현재 proposal 분포는 `w_i = 0.2/N + 0.8 softmax(log_priority)_i`, lineage coefficient 0.25, log priority clamp [-4,4], 새 event increment [-1,1]이다. 가장 큰 current weights는 cached-head N156-R07 `0.057101792`, immutable binding N156-R01 `0.054767688`이고 causal trace N156-R09는 `0.047761877`이다. proposal weight는 posterior나 성공확률이 아니다.

실제 event들:

| Candidate | Namespace / contrast | Increment |
|---|---|---:|
| N156-R01 | cost, model_gate/legacy155 | +0.0914451421 |
| N156-R07 | cost, Q/P | +0.1620147375 |
| N156-R03 | learning, Q/P | +0.0001961206 |
| N156-R03 | strength, Q/P | 0 |
| N156-R09 | cost, T/G | -0.0124009254 |
| N156-R09 | learning, T/G | +0.0018254415 |
| N156-R09 | strength, T/G search | 0 |
| N156-R09 | strength, T/B search | 0 |
| N156-R09 | strength, T/G weight | 0 |

`harness156.register()`의 dedup key는 plan/binary/scoring/panel/rules/namespace/resource-estimand와 raw component name을 사용한다. Contrast 이름 변경만으로 다시 credit을 받을 수 없다. Cost·learning·strength는 서로 다른 목적이지만 overlapping data여서 독립 replication으로 세지 않는다. 가족이 빠지면 performance event를 막으며 남은 family만 renormalize하지 않는다.

157에서 유용한 최소 업그레이드:

- 생성 후보의 parent lineage뿐 아니라 **실행 consumer와 estimand**를 명시해, 온라인 memory의 음수 strength를 offline teacher의 양수 학습 signal과 합쳐 평균내지 않는다.
- 현재 finite weights를 새 prior로 이관하되 원 데이터는 재credit하지 않는다.
- P/PC/Q의 numerical-parity 결과와 cost evidence를 연결한다. PC/P byte divergence가 있으면 cache-only attribution을 제한하고 별도 consumer로 기록한다.
- 모든 archived candidate의 유효 component와 failure context를 탐색 대상으로 유지하면서 실제 구현·훈련된 consumer만 새 성능 evidence를 받는다.
- 새 결과의 unknown/void/error를 draw로 바꾸지 않으며 completion bounds와 sampling CIs를 구별한다.

## 6. 정확한 구현 연결점

| 구현 대상 | 기존 소스/함수 | 필요한 변화 |
|---|---|---|
| P reference | `fit156.py::_correction` | 원래 autograd, float32 graph, projection/guard/rollback를 reference로 보존 |
| Q cached algebraic | `fit156.py::_correction_cached`, `_cached_snapshot`, `_head_pullbacks`, `_cached_guard_parts` | source-bound 기존 경로 재사용 |
| New PC | 별도 `fit157._correction_cached_autograd` | post-base hidden/value snapshot + 원래 policy head autograd; 같은 loss/guard/serialize; 비-policy bytes 불변 |
| Fit capture | `fit156.py::GradientCapture`, `_write_archive`, `actual_fit` | PC head streams/provider/counters 명시; original pre-update gradients 저장 |
| Native binding | `src/mcts/state152.rs::bind156`, `search156`, `Binding156` | 새 horizon policy는 future realized savings를 읽지 않고 caller-known episode information만 사용 |
| Causal controller | `src/mcts/memory156.rs::decide156`, `TraceState156` | query clock, reset-on-binding, measured whole-lifetime overhead 유지 |
| Native feature/model protocol | `research156.Native`, `learning152.Net/read_model/bytes_net` | 새로운 per-lane 학습 결과가 실제 native inference에 들어가는지 검증 |
| Dataset exclusion | current data `EXCLUSION157.json`; `NEXT157_DEPENDENCY_INDEX.json` | 152–156 full/feature/semantic root exclusion을 source identity로 재사용 |
| External adapter | `asset_snapshot156.py`, `external156.py`, retained `external152.py` | 모든 eight runtime route actual 사용; 동일 resource comparison은 별도 계약 |

PC/P는 같은 수학적 gradient더라도 full graph와 cached graph의 부동소수 연산 차이가 발생할 수 있다. `_correction_cached`가 현재 `torch.no_grad()` 안에서 만든 `parts`는 autograd graph가 없으므로 그 객체를 그대로 PC autograd에 넣으면 안 된다. Hidden/value만 detached snapshot으로 두고 `net.policy(hidden)`와 원래 loss를 grad-enabled context에서 다시 구성해야 한다. 최종 serialized candidate와 original P의 raw bytes를 비교하고, 첫 차이의 tensor·operation·guard decision을 기록한다.

기존 focused tests는 `test_fit156.py`와 `fit_test_api156.py`에 있다. Real Torch와 actual SmallNet serialization을 쓰며, `QUARTZ_FIT156_TEST_API`로 validated API를 주입할 수 있다. `actual_fit`은 기존 artifact directory가 비어 있지 않으면 덮어쓰지 않는다. Source/API identity와 primary gradient archive를 저장한다.

현재 남은 old P/Q 진단 capsule은 Go9_cn 및 Gomoku15_Renju × seeds1565101/1565103 × P/Q의 8개다. 처음 divergence를 조사하기에 맞춰 남긴 입력이며 원래 전체368 fit의 raw gradients를 다시 조사할 수 있다고 가정하면 안 된다.

## 7. 백업과 정리의 실제 상태

외장 `/mnt/extdrive`는 실제 mounted fuseblk이다. `/mnt/extdrive/QuartzResearch`는 현재 비어 있다. 과거 docs의 외장 checkpoint paths는 consolidation으로 퇴역한 상태다.

현재 전체 보존 archive는 아래 하나다.

- `/home/cosmosapjw/Dropbox/personal_projects/quartz_consolidated_20261205.tar.gz`.
- 3,792,646,639 bytes.
- SHA256 `26109b0f0dcca045faf403c04579310817d5de7d0ec4e3990d5b67e66d0b5e7e` (sidecar 및 보존된 receipt의 기록; 이번 agent는 3.79GB 전체를 다시 읽지 않았다).
- Receipt `/home/cosmosapjw/Dropbox/personal_projects/quartz_consolidated_20261205.receipt.json`; sidecar SHA256 `9fb68bde594486b4ef8d5c2af6630e566027e40ba3df9a67a1c9d2b12e4dc1e4`.

Receipt에는 cloud readback, self-contained Git bundle, 필요한 historical heads, current data copy, post-cleanup M46 actual probes 및8 external route probes가 기록돼 있다. 이미 완료된 closure를 이번 연구의 fresh performance data로 세지 않는다.

부모가 새 stage backup을 만들 때 이 archive의 고유 역사·payload·selected diagnostic bytes를 실제 새 보존 집합이 포함하는지 확인하기 전에는 단순히 '이전 백업'이라는 이유로 삭제하면 안 된다. 새 stage deltas만 있으면 원본 archive는 중복본이 아니라 base dependency다. 각 단계의 exact commit push와 변경된 payload backup은 작게 누적할 수 있으며, ancestor-dominated delta만 통합본 확인 뒤 정리하는 방식이 사용자 요청과 부합한다. 실제 final archive를 교체할 때는 기존 unique dependency closure가 보존됐다는 근거가 필요하다.

## 조사 결론

Origin157 실행에 필요한 source, CPU Torch environment, native23 lanes, 외부8 protocol routes, old teacher/fit 진단 입력 및 완전한 후보 lineage는 현재 남아 있다. 핵심 장애는 자료 부재가 아니라 오래된 절대경로와 새 연구 계약의 연결이다. 현재 제공된 relocation helper를 사용하고, 이번 연구의 새 teacher→student consumer와 PC 대조 경로를 구현하면 실제 다중 게임 훈련·평가로 즉시 이어갈 수 있다. 원래 P2는 유지하고 새 유한 패널 결과와 따로 판정해야 한다.
