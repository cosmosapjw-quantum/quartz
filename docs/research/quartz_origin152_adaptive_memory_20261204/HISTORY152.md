# Origin152 R01–R04 — 원 기획, 기존 메모리 구현, 역사 후보와 구성적 재사용

상태: **source-read / derived / proposed**. 이 문서는 원전·현재 코드·과거 결과를 연결하는 한 번의 유한한 constructor pass다. 이 child는 엔진 코드 수정, 빌드, 대국, NN 학습, commit/push, 백업 삭제를 수행하지 않았다. 뒤 단계의 후보 표시는 parent가 실행할 적용안의 stage label이며 R05–C10 완료를 뜻하지 않는다.

기준 source snapshot은 `58a044e2588a81ae21e9c52a808b80a93ad117ea`다. 최초 직접 관측 working HEAD는 `a4cf4ae058dbe13625db0a9c5a1e584ee2d47b27`였고 parent가 단계별 게시를 진행하므로 모든 역사 hash/search는 immutable BASE로 고정했다. 재사용 가능한 실제 신규 경로는 **heuristic/capacity retirement → 별도 소유의 typed cut 보존 → 상황 변화 감지 → 유효성별 재사용 → fresh MCTS branch**다. TTL/LRU, cooldown, hibernation이라는 단어 자체는 신규 기여가 아니다.

## 1. 원전 identity와 drift watchdog

| 원전 | 완전 commit | 파일 SHA256 |
|---|---|---|
| `docs/THESIS.md` | `7241ad0cfe1e92f28bd8cded5ad5f9fe7d4b4eab` | `02ffa31af60ecbb1fa46f8bfebe4590caa365aca22f3c3d17817017a8ef5cb8f` |
| `docs/CONTROLLER_NOTES.md` | `15f3a1986a00d548d3da56dab8233b336e931aee` | `1491beadd124609730b9778b6ce435b086077b4992186964eb9766bfafd4291b` |
| `docs/legacy/mcts_study/thermodynamic-mcts-research-proposal_1.md` | `3bcaa435b6bdca2f821f8990230ea05ddf251a2f` | `995e790cbe97938b44e1c04be51046e850d3760448b7270c8361b4c823a127c7` |

세 원문을 `git show`로 직접 읽고 bytes hash를 새로 계산했다. 이는 원전 byte identity이며 지금 제안한 알고리즘의 성능 검증이 아니다. `AGENTS.md`도 직접 읽었다. 보호된 foundry ZIP/PATCH와 원 worktree는 수정하지 않았다.

### 보존할 목적과 허용된 명시적 확장

- **P1:** 계산 선택과 중단을 예상 decision-loss 감소/계산가격에 연결한다. 메모리 hit 수, cache occupancy, GM처럼 보이는 작은 tree를 독립 최적화 목표로 삼지 않는다. 메모리 유지·검색·복원도 계산 action과 비용에 들어간다. 현재 제안식의 예측값은 근사·가설이며 true posterior VOC를 구현했다는 주장이 아니다.
- **P2:** 원래 7×7 Gomoku short-budget, A1/legacy anchor 대비 NN-eval 30% 감소+predeclared noninferiority라는 별도 주장을 유지한다. 다게임 small-NN, memory microfixture, CPU 절감으로 원래 P2의 성립을 대신하지 않는다.
- **P3:** GM macro statistics와 oracle VOC-tightness는 offline 검증 대상이다. high-budget oracle 결과를 runtime control 입력으로 넣어 tightness를 만들어내면 drift다. Runtime의 계산가치 근사와 analyst의 oracle 측정량은 이름과 데이터 경로로 구분한다.
- **P4:** CPU 비용은 실제 wired path에서 측정한다. 새 메모리에는 소유 payload, header/index, allocator/arena high-water, 직렬화/압축, revalidation, NN calls와 전체 lifetime CPU를 모두 포함한다.
- **분리된 controller:** `CONTROLLER_NOTES`는 root score shaping과 all-depth parallelism을 분리하며 interior selector는 표준 PUCT라고 명시한다. 별도 metacontroller가 owned cut을 유지하고 계산을 고르는 구조를 보존한다. 만일 interior heuristic edge suppression을 추가한다면 이것은 root-only shaping에서의 **명시적 확장**이다. 코드가 그런 확장을 했는데 완전히 같은 구조라고 쓰지 않는다.
- **정보·비평형 표현:** legacy는 Shannon information, finite-sample uncertainty, 실제 overhead를 지지하고 literal thermodynamic superiority는 부정한다. 현재 요구한 정보·제어·게임·비평형 틀은 \((live\ graph,dormant\ store,belief,epoch,budget)\)의 augmented computational process로 정식화할 수 있다. changing tree/kernel에 equilibrium, detailed balance, entropy production의 물리 단위를 자동 부여하지 않는다. \(k_B,c,\hbar\)가 등장하는 물리 model을 주장하지 않으므로 이 연구의 정보량은 nat/bit, 비용은 s·byte·NN call이다.

원전의 두 표현은 그대로 수입하지 않는다. 첫째 legacy의 “유일한 확률분포는 empirical visits”는 현재 NN prior, belief, proof acquisition model과 같은 측도가 아니다. 각각 확률공간과 evidence type을 명시한다. 둘째 legacy의 \(H_{\rm empirical}+0.5/N\)은 일반 Miller–Madow 식이 아니다. 자연로그·고정 양의 support·i.i.d. multinomial 조건에서 Taylor 전개는 E[Hhat]−H≈−(1/2)Σ Var(phat_i)/p_i=−(K−1)/(2N)을 준다. 따라서 leading correction은 (K−1)/(2N)이며 그 표본 가정이 필요하다. 여기서는 이 보정을 adaptive MCTS confidence로 사용하지 않는다.

**구체 watchdog:** 객체 → 관측 결함 → 영향 → 최소 교정의 형식으로 충분하다. (i) A11 “resurrection” label → owned lifecycle 없음 → label을 구현 성공으로 오인 → 실제 detach/restore event를 만들고 상태를 기록. (ii) TT slot removal → arena bytes 생존 → entry count를 RAM 절약으로 오인 → unique payload/allocated high-water 별도 측정. (iii) proof/cache hit → empirical \(N,W\) 증가 → 거짓 표본 → typed import 및 fresh counters. 이 세 항목을 해결한 뒤 다른 포장 감사로 되돌아가지 않는다.

## 2. 기존 구현에서 무엇이 실제로 있고 무엇이 다른가

아래는 해당 snapshot의 코드 경로를 읽은 결과다. 이 child가 기존 테스트를 다시 돌렸다는 뜻은 아니다. 전체 파일 identities는 `provenance152.json:sources_read`에 있다.

| 실제 source / 함수 | 현재 존재하는 동작 | Origin152에 재사용할 부분 | 실제 dormant reactivation과의 차이 |
|---|---|---|---|
| `quartz/memory126.py:Memo126` | full17-plane input bytes, frozen model identity, per-search/game LRU128; mode3 colored-mask reachability 삭제 | input/evaluator identity, real/logical call 구분 | scalar policy/value 응답 cache다. model 변화는 assert로 막으며 retired topology를 저장·복원하지 않는다. |
| `src/mcts/tt.rs` | open-addressed TT, window에서 낮은 \(n_{\rm total}\) slot eviction; bump arena는 bucket drop까지 bytes 유지 | duplicate lookup semantics, arena 비용 실제 확인 | duplicate elimination과 heuristic candidate pruning은 다른 사건. slot eviction이 owned dormant archive나 RAM 해제를 의미하지 않는다. |
| `src/mcts/mod.rs:advance_root/replace_root_state` | 이미 materialized한 chosen child를 root로 승격, 실패 시 engine 재구축 | root handoff 및 ordinary subtree reuse baseline | 과거 삭제한 branch를 별도 저장소에서 되살리는 경로가 아니다. |
| `src/mcts/policy/reservoir.rs` | quantile live-set prune, cooldown, `is_eligible/add`로 재진입 허용 | bounded live set와 no-thrash control | 재진입 개념은 이미 있다. 이 파일은 edge position/cooldown을 저장하며 full cut·history·evaluator payload는 저장하지 않는다. inspected Rust references는 module export/tests 중심이며 이를 현재 핵심 wired policy라고 단정하지 않는다. |
| legacy `candidates.py:DynamicLiveSetParticleSkeleton` | hidden action weight에 resurrection_fraction을 실제 가산; CHALLENGE proposal | low-prior/hidden candidate coverage의 기존 대조군 | persistent retired-node ownership/state machine 없음. |
| current `quartz/idea_foundry/search.py:A11`, Rust foundry A11 | ParticleGroup.active/hibernating 필드, top-ranked resample proposal, reversible-hibernation guard text | 기존 proposal contract/axis identity | current Python weight/propose에서 resurrection_fraction 필드를 사용하지 않음. Rust도 seed proposal이다. dormant cut의 payload 복원과 혼동하지 않는다. |
| `proof130.rs:Controller/Memory131` | rule-state exact WDL cert lookup/import/export, exact interval meet와 parent propagation | proof와 empirical \(N,W\) 분리, sound meet, local action witness | exact facts의 persistence는 이미 구현. 모든 pruned empirical node를 보존하는 장기기억은 아니다. |
| `proof132.rs:first/second/orbit` | D4 rule orbit, coherent finite panel로 1/2-step proof 구매, family support 분리 | complementary query model, rule-only symmetry | 비근시적 계산 선택과 rule-memory symmetry는 신규 아님. evaluator/history symmetry를 자동 인증하지 않는다. |
| `proof130_graph133.rs:Memory131::prune133` | 현재 root와 colored containment가 맞는 cert/orbit만 유지; removed cert를 JSON log로 반환 | prune reason, removed provenance, 현재-root reachable subset | removed bytes를 runtime dormant tier에 넣거나 later restore하는 경로는 없음. 같은 monotone placement game에서 진짜 unreachable branch는 이후 같은 played line에 다시 reachable해지지 않는다. |
| graph133 +134/136/137 | shared reverse cone, proof-index, topology-change invalidation, epoch/slot memo, memory deletion interventions | changed-dependency wake index와 실제 lifecycle cost | live proof scheduling/cache 재사용이지 전략상 retired cut의 소유·reattach는 아니다. |
| `hetero138.rs:Memory::prepare` | full path key로 exact fact 보존; prefix 밖 삭제,3000 초과면 clear | 다게임 full-history prefix, generic fact typing | capacity policy는 최적 retention이 아니라고 직접 적혀 있다. 제어 가능한 STM/LTM와 reconstructed NN branch는 없다. |
| `prefix125.rs`, `contract129.rs` | fixed-horizon prefixes, exact terminal repeated-path contraction, logical visits와 rounding semantics 보존 | bounds와 실제 paid/logical debit, cold/fresh 비교 | terminal replay는 선언한 원래 trajectory에 대응하는 logical visits다. proof hit나 restore를 임의 simulation으로 세는 허가가 아니다. |

강한 차별점은 “캐시가 있다/없다”가 아니라 **어떤 identity의 어떤 payload를 어느 owner가 보존하고, 왜 사라졌던 계산이 어느 사건에서 실제 live 계산으로 다시 들어오는가**다.

## 3. 원전·기존 결과 → 구체적 재사용

### 외부 primary sources의 제한된 적용

[ARC, Megiddo & Modha, FAST2003, §IV와 Figure4](https://www.usenix.org/legacy/events/fast03/tech/full_papers/megiddo/megiddo.pdf)는 recency/frequency 목록과 evicted-key ghost directory를 이용해 partition을 적응시킨다. N152-R02는 이 replacement 원리를 명시적으로 재사용한다. ghost key 자체에는 되살릴 node payload가 없으므로 owned cut은 별도 보존해야 한다. ARC의 uniform-page/demand-paging 모델과 empirical hit-rate 결과는 변동 크기 search cut의 decision utility 또는 다게임 성능 정리를 주지 않는다.

[Russell & Wefald, IJCAI1989, §2·§4·마지막 limitations](https://www.ijcai.org/Proceedings/89-1/Papers/053.pdf)는 computational action을 utility/cost 관점에서 선택하며 myopic single-step approximation의 한계를 명시한다. N152-R04/R09/R10은 이를 proof132/145의 기존 finite model과 연결한다. 같은 자료를 근거로 임의 approximate scheduler가 전역 최적이라고 주장하지 않는다. 특히 shared graph에서는 한 computation이 여러 root action에 영향을 줄 수 있어 one-top-level-action 가정을 그대로 쓰지 않는다.

### 보존할 과거 실패의 유용한 부분

아래 수치는 과거 report에서 읽은 **reported historical result**다. 이번 child가 raw 대국을 재실행하거나 독립적으로 검증한 수치가 아니다. 해당 report는 immutable BASE reference로 보존된다.

| 과거 family / 근거 문서 | 유용한 부분 | 실패 또는 한계 | 152 적용 |
|---|---|---|---|
| legacy15 bank: CORE/ALL/SHORT/SEQ_CERT | short-budget baseline, sequence/certificate accounting | full candidate mass는 성능 posterior가 아님 | R01/C02 lifecycle baseline 및 C10 context archive |
| ENTROPIC/FISH/INFO_PAIR/INTERACTION/PREDCODING | uncertainty/interaction features, complementary observations의 후보 근원 | 정보 증가·좋은 proxy가 decision gain과 같지 않음 | R03 trigger와 R04 packet features; decision-loss로 판정 |
| MEAN/DIAG_LCB/NET_LCB/HURDLE/PAID_ALL/GUARD_REUSE | recommendation/risk/cost/guard 분리 | uncalibrated confidence·paid work 무시·selection bias 위험 | R06 full lifetime counterfactual, C06 bypass, C08 audit |
| 111–113 exact forcing/frontier variants | sound exact readout, sparse sibling continuation | screened profile/cache의 부가비용과 낮은 reuse | R08 compact proof cuts, retain useful certificates only |
| 114–118 KG/readout/stop/prune variants | empirical selection와 exact readout 분리 | endpoint belief나 interval shrink가 proof success/real gain을 보장하지 않음 | R03 typed trigger, R04 complementary causal relevance |
| 119–125 frontier/obligation/calibration/prefix | partial proof state, continuation slices, paid cap, fixed horizon | same proof cold restart와 approximate obligation cost | R04 packet, R09 header-first, R10 retention horizon |
| 126/127 input-memory/typed identity | actual input bytes, rule/evaluator identity 구분 | board-only state와 input history alias; frozen-only cache | R01/C01 typed cuts, R07/C04 stale revalidation |
| 128/129 resident graph/contraction | cold-statistic structural reuse, real visits 유지 | warm-count credit와 exact graph equivalence는 다른 주장 | R05 owner conservation, C02 fresh branch |
| 130/131 proof metacontrol/acquisition | value가 미정이어도 decision certificate 가능; exact memory imports |131 purchased jobs가 거의 gain을 만들지 못함; WDL endpoint mass는 success model 아님 | R04 zero-myopic packet, C06 acquisition price |
| 132 coherent nonmyopic purchase | finite conditional second query와 family support | T는 G보다 queries131 vs67, 같은906NN와 같은 observed gain; 단순 two-step 강제는 불리 | bounded packet만 유지, zero-gain automatic two-step 금지 |
| 133/134 graph indexing | graph seed로 fresh proof 줄임, reverse dependency correctness |133 W/C CPU1.0112;134 WH/B CPU1.017828: 비용이 index upkeep으로 이동 | R03 sparse events, C03 allocated bytes, C06 whole-path gate |
| 135/136 priced intervention | pre-query gate, matched continuation, rare pivotal leaf | calibrator generalization 실패; local planner 속도는 whole request gain 아님 | R06 direct/total effect, R09 inspect cost |
| 137/138 memory metacontrol | old fixture에서 direct retain5 vs reset9 NN, no-new-purchase 통제 가능; ordinary acquired facts 가치 | new cohort의 purchased memory 우월성 일반화 실패; generic all-history prefix memory cost | R06 direct reusable fixture, R10 source debit; 새 panel credit과 분리 |
| 139–143 teacher/risk/evaluator-specific variants | exact dominance teacher transform, evaluator-specific fit, changed-frontier event hook | better teacher pointwise≠student strength; reference regret≠minimax; many aliases | C05/C07 matched input correction, C08 rejected-entry labels |
| 144–147 authentic expansion/protected learning | E/X same-state labels, gradient protection, finite guard, measured observer cost | class imbalance, weak/generalization evidence, export overhead | C05 paired retired-state correction; existing projection는 새 발명 아님 |
| 148–150 decision learning/lean ABI | actual exact labels, box-risk, lean export, action alias rules | S5 harm; overhead; surrogate optimization가 play improvement를 보장 안 함 | C01 typed actions, C05 zero-difference null, C06 cost controls |
| 151 LC151/route | signed same-state repair, family/component credit, actual full-history native API | LC151/B superiority unresolved; all23 route baseline; NN7 teacher benefit unestablished | C04 actual updated NN, C05 teacher repair, C06 cheap memory bypass |

151 결과의 특정 양성 수치를 152 memory의 새 독립 evidence로 다시 세지 않는다. S5의 실패를 “기억이 없어서”라고 소급 설명하지도 않는다. 원래 failure context를 남기고 memory가 바꾼 입력·행동·비용에만 새 attribution을 준다.

## 4. R03 정의와 claim boundary

Node identity 하나로 모든 데이터가 공유되지는 않는다.

\[
K_R=(game,rules,rule\text{-}sufficient\ state),\quad
K_E=(K_R,full\ evaluator\ input,encoder,model,buffers,convention),
\]
\[
K_S=(search\ session,parent\ edge,simulation\ receipt\ ownership).
\]

같은 \(K_R\)에서 sound proof meet를 할 수 있어도 \(K_E\)가 다르면 neural response를 공유할 수 없다. 같은 state graph를 가리켜도 \(K_S\)의 다른 반복을 독립 표본으로 합치는 정당성이 자동으로 생기지 않는다. 실제 반복이 없는 restoration에는 새 \(N,W\)가 없다.

Retirement reasons도 구분한다.

1. **TT duplicate:** 기존 동일 객체를 참조한다. 별도 forgotten candidate로 만들지 않는다.
2. **Sound exact dominance:** 동일 rule/root/utility에서 범위를 좁혀도 기존 지배 관계는 사라지지 않는다. memory에는 근거를 보존하되 부활 보너스를 주지 않는다.
3. **Heuristic/soft pruning:** 현재 evaluator·통계·자원 상황에서 제외했으므로 그 premise가 바뀌면 검토할 수 있다.
4. **Currently unreachable:** placement monotonicity가 보장되면 같은 실제 진행 경로에서 재도달 불가다. cross-game reuse/alternate analysis branch는 별도 scope다.
5. **Capacity eviction:** 데이터 가치가없다는 결론이 아니다. owned payload가 살아 있으면 비용을 지불해 복원할 수 있다.
6. **Stale evaluator:** exact rule facts와 structural recipe는 살아 있을 수 있지만 old neural outputs와 empirical moments를 현재 평가의 증거로 가져오지 않는다.

설계 가설은 “retired node retention이 때때로 재계산을 피하거나 놓친 후보를 되돌릴 수 있다”이다. net efficiency, strength, original P2는 실험에서 판정한다. 따라서 retain-all이 우수하다거나 메모리가 반드시 효율을 높인다는 주장을 하지 않는다.

## 5. R04 실제 구성과 대표 예제

### 5.1 Zero-myopic certificate pair

세 root action의 가능한 값이 모두 \([-1,0]\)이고, robust simple regret를

\[
R(B)=\min_i\max\{0,\max_{j\ne i}U_j-L_i\}
\]

로 둔다. 처음에는 모든 \(i\)에 대해 competitor upper0과 자기 lower−1이 있으므로 \(R=1\)이다. dormant cert \(c_a:a=-1\)만 복원해도 \(b,c\) 둘 다 \([-1,0]\)여서 \(R=1\)이다. \(c_b:b=-1\)만 복원한 경우도 같다. 둘을 함께 복원하면 \(c\)의 lower−1은 다른 두 upper−1보다 작지 않으므로 \(R=0\)이다. 따라서

\[
G(\{c_a\})=G(\{c_b\})=0,\quad G(\{c_a,c_b\})=1.
\]

cert당 비용이 decision-loss 단위로0.1이면 singleton net−0.1, pair net0.8이다. \(c\)의 값을 알아내지 않아도 최적 action 선택은 인증된다. 이 interval 계산과 two-step complementarity는 **proof132에서 이미 사용한 성질**이다. 152의 새 응용은 각각의 즉시 gain이0이라는 이유로 둘 다 버리지 않고, **retired pair의 공동 소유·복원**을 값으로 평가하는 것이다. 둘이 같은 cert의 aliases라면 pair gain은 생기지 않는다.

### 5.2 Heuristic retirement가 뒤집히는 최소 상태

현재-root의 서로 다른 action \(a,b\)를 생각한다. \(a\)의 NN 추정값0.4, \(b\)의 값0.1 때문에 \(b\)를 soft-retire했다고 하자. 실제 terminal/proof 관측이 \(a=-1\)을 알려주면, \(b\)는 여전히 possible value \([-1,1]\)를 갖는다. retired record의 prior나 old \(Q\)를 사실로 수입할 필요는 없다. \(b\)의 full state를 복원하여 current evaluator로 초기화하고 fresh simulation을 할 수 있다. 여기서 성공 조건은 단순히 \(b\)라는 이름을 다시 출력하는 것이 아니라 저장된 cut lineage의 real reattachment와 새로운 completed visit다.

반대로 \(b\)의 exact upper−1, \(a\)의 exact lower0으로 지배가 인증됐다면 동일 root·rule·utility의 sound refinement로 \(b\)가 다시 우월해질 수 없다. 그 경우 “초기 pruning은 항상 틀릴 수 있다”는 blanket resurrection은 잘못이다.

### 5.3 검사할 가치와 전체 복원할 가치는 다르다

10단위의 재계산을 피할 usable payload일 확률0.2, wake 비용2라면 무조건 wake의 평균 net는 \(0.2\times10-2=0\)이다. 완벽한 compatibility header를0.1비용으로 읽고 usable일 때만 wake하면 \(0.2(10-2)-0.1=1.5\)다. 이 toy model은 header-first option value가 가능함을 보인다. 실제 header가 무정보이면 검사비용만 손해이고, 예측 모델을 calibrated fact로 승격할 수 없다.

### 5.4 그다음 구현할 세 변화

1. **N152-R01 owned cut:** 원본 arena/TT가 사라진 뒤에도 full typed reconstruction이 가능해야 한다.
2. **N152-C02 actual reattachment:** soft-retired node가 premise 변화 후 실제 active edge로 복귀해 fresh visits를 받아야 한다.
3. **N152-C04 updated-evaluator restore:** 실제 작은 NN update 전후에 old structure/proof는 재사용하되 current neural output을 다시 받아야 한다.

R02 tier adaptation, packet policy, label-learning extension은 이 경로를 대신하지 않는다. 제안20개를 모두 구현했다고 주장하지 않고 parent가 실제 active/partial/reserve 상태를 단계별 기록한다. 다음 코드 검증의 핵심 실패 예제는 source arena 해제, 두 번 restore, 같은 board·다른 history, NN epoch 변경, exact loss의 부적절한 부활, 무재사용 scan workload다.

## 6. 단계별 candidate application

정확한 equations, constructions, failure addressed, assumptions, priorities, falsifiers와 bounded novelty search receipts는 `candidates152.json`에 있다. 각 application의 기반 수학/자료구조가 새롭다는 주장이 아니다.

| Stage | Candidate | Application | Priority |
|---|---|---|---|
| R01 | N152-R01 | Typed dormant-cut ownership | ACTIVE_1 |
| R02 | N152-R02 | Cost-valued adaptation of short and long memory | RESERVE_AFTER_LIFECYCLE |
| R03 | N152-R03 | Dependency-triggered wakeups | INTEGRATE_WITH_ACTIVE_2 |
| R04 | N152-R04 | Complementary dormant proof packets | BOUNDED_RESEARCH_EXTENSION |
| R05 | N152-R05 | Idempotent empirical receipt ownership | REQUIRED_CONTRACT |
| R06 | N152-R06 | Retirement opportunity counterfactuals | REQUIRED_FALSIFICATION |
| R07 | N152-R07 | Evaluator-epoch selective revalidation | ACTIVE_3_THEORY |
| R08 | N152-R08 | Proof-cut compression with explicit AND/OR obligations | RESERVE_COMPRESSION |
| R09 | N152-R09 | Header-first retrieval as an information purchase | COST_EXTENSION |
| R10 | N152-R10 | Finite-horizon retention option value | DERIVED_MODEL_RESERVE |
| C01 | N152-C01 | Typed merge/fork restoration protocol | REQUIRED_API |
| C02 | N152-C02 | Real same-root reattachment after soft pruning | ACTIVE_2 |
| C03 | N152-C03 | Shared payload bytes without identity collapse | MEMORY_ACCOUNTING_EXTENSION |
| C04 | N152-C04 | Rehydrate across an actual NN update | ACTIVE_3 |
| C05 | N152-C05 | Retired-state same-input label correction | LEARNING_EXTENSION |
| C06 | N152-C06 | Memory-path bypass before expensive reconstruction | REQUIRED_COST_CONTROL |
| C07 | N152-C07 | Teacher mass transfer to a recalled legal alternative | LEARNING_RESERVE |
| C08 | N152-C08 | Randomized audit of missed dormant opportunities | CALIBRATION_RESERVE |
| C09 | N152-C09 | Transactional restore with preserved failure evidence | REQUIRED_VERIFICATION |
| C10 | N152-C10 | Resource-context reactivation of historical candidate families | REQUIRED_HANDOFF |

## 7. 역사 보존 범위와 정확한 개수

`provenance152.json`에는 다음을 보존했다.

- 151이 수집한 historical registry source137개와 definition source153개, 합계290개의 실제 BASE bytes를 읽어 SHA256을 재계산했다. 기존 record와의 mismatch는0이다.
- canonical registry60파일에서 contextual registry-ID991개, literal ID 문자열335개를 열거했다. 같은 `B`가 여러 game/evaluator/proposal namespace에 등장하고 alias·status catalog도 존재하므로 **991개 독립 알고리즘이나 실험**이라는 뜻이 아니다.
- Origin150의67개 proposal block과 legacy15개 bank/mass를 source SHA·JSON pointer로 보존했다. 최신151의20개 application과 `JOC151→N151-01` alias도 보존했다.
- Foundry current26개와 legacy24개는 서로 다른 catalog로 식별했다. 같은 A번호라고 의미를 합치지 않았다.
- 각 candidate occurrence는 원 source path/hash, JSON 또는 AST pointer, canonical payload content hash, first/latest occurrence와 source-path 목록을 갖는다. 원본을 재작성·삭제하지 않았다.

범위는 **BASE에 남아 있는 canonical registry container의 explicit candidate IDs**다. 모든 binary/PDF, 모든 과거 git version, prose에 한번 언급된 모든 이름까지 새 후보로 세었다는 뜻은 아니다. 290개 source bytes 재검증은 과거 numerical claims의 독립 재실험도 아니다. 이 구분으로 전체 후보를 보존하면서 이번 실험의 범위는 active3개 중심으로 닫는다.

## 8. 검증 상태와 다음 최소 조치

- **source-read:** 원전3개, AGENTS, source paths, canonical registry 및 관련 historical reports 직접 확인.
- **BYTE_IDENTITY checked:** 원전 commits/blobs/SHA와 inherited290 references. Typed semantic claims는 이 hash 검사로 자동 인증하지 않는다.
- **derived:** exact/empirical/evaluator ownership 구분, complementary packet, header option construction, candidate equations의 명시 조건.
- **NOT_RUN by this child:** 엔진 build/tests, current152 code mutation, training, games, publication, archive restore. Parent의 실제 실행 결과로만 이후 status를 바꾼다.
- **bounded novelty:** 20개 regex를 immutable BASE의 src/quartz/docs/research/scripts/research/prototype에서 실행했다. R02/R04는 관련 기존 match가 있고 그 내용과 output digest를 보존했다. 대부분 query의 무일치는 제한된 text-search 증거이며 전역 신규성 증명이 아니다.

즉시 parent가 할 일은 R02에 실제 reuse조건을 통합하고 R04에 위 최소 구성을 수록한 뒤, 선택한 R05 이후 유도·독립 검증을 거쳐 C-stage의 owned lifecycle을 구현하는 것이다. 이 child는 이 artifact로 한 번의 작업을 종료한다.

## skill_context_used

PhysMath Research Loop1.3.0, package `c43/physmath-research-loop`의 `SKILL.md`, `references/POLICY_INTEGRATION.md`, `references/THEORY_LOOP.md`(R1–R4 적용), `references/SUBAGENT_MODE.md`를 실제로 읽었다. Stage scope, nonrecursive finite pass, source→reuse 연결, 수식·counterexample 구성, typed identity, old failure preservation, stage completion과 proposal label 분리를 실제 산출물에 적용했다. Parent instructions에 따라 재귀 delegation은 하지 않았다.

## 대표 구성의 실제 계산 readback

동일한 네 interval profile의 모든 WDL completion(8/4/4/2개)을 Python 정수로 열거하여 minimax regret를 계산했다. 결과는1/1/1/0으로 위 유도와 일치했다. Fraction 계산에서 pair net=4/5, direct wake net=0, perfect-header option net=3/2다. 이는 finite toy-model 산술 검산이며 엔진 구현 검증이나 대국 결과가 아니다.
