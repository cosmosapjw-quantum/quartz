"""Build the final report from measured, locked Origin101 artifacts."""
from paths101 import *
import math

def f(x,n=6):return f"{x:.{n}f}"
def interval(v,n=6):return "["+", ".join(f(x,n) for x in v)+"]"
def bb_interval(z):
    b=z["bayesian_bootstrap"]
    return [b["lower_quantiles"]["0.025"],b["upper_quantiles"]["0.975"]]

def main():
    a,m,t,w=map(lambda n:read(D/n),["MAIN_ANALYSIS101.json","MULTIAUDIT101.json","TIMING101.json","WEIGHT_UPDATE101.json"])
    assert (D/"REVIEW_CODE101.md").exists()
    total=a["physical_totals"]["games"]+m["total_games"]
    calls=a["physical_totals"]["calls"]+m["total_game_calls"]
    moves=a["physical_totals"]["moves"]+m["total_moves"]
    mainrows=[]
    for lane,arms in [("NN",["COMPACT_GEOM","PAID_PRIOR","PC_ADD","PC_JOINT"]),
                       ("RAPFI",["D100","H50","D50","BROAD4"])]:
        for arm in arms:
            s=a["lanes"][lane]["arms"][arm]["summary"]
            mainrows.append(f"| {lane} | {arm} | {s['W']} / {s['D']} / {s['L']} | {f(s['score'])} | {f(s['own_calls'])} |")
    multirows=[]
    for lane in ["chess","go5","go9","hex_rollout","hex_mohex","hex7_rollout","hex7_mohex"]:
        z=m["lanes"][lane];v=z["contrasts"]["H50-D100"];o=z["arms"]["H50"]["outcomes"]
        multirows.append(f"| {lane} | {z['counts']['games']} | {o.get('win',0)}/{o.get('draw',0)}/{o.get('loss',0)}/{o.get('censored',0)} | {interval(v['mean_utility_delta_bounds'])} | {interval(bb_interval(v))} |")
    timerows=[]
    for strat in ["historical_active","fresh_early"]:
        for arm in ["PAID_PRIOR","PC_ADD","PC_JOINT"]:
            z=t["summaries"][arm+":"+strat];v=z["contrasts"]["NATIVE_LAZY-PYTHON"]
            timerows.append(f"| {strat} | {arm} | {z['families']} | {f(z['modes']['PYTHON']['mean_cpu_ms'],4)} | {f(z['modes']['NATIVE_LAZY']['mean_cpu_ms'],4)} | {f(v['ratio_of_family_means'],4)} | {interval(v['ratio_credible95'],4)} |")
    weightrows=[]
    for k in sorted(w["new_bank"]):
        credit=w["operator_credits"].get(k)
        mult=math.exp(max(-1,min(1,credit["families"]/(credit["families"]+8)*credit["mean"]/.1))) if credit else 1.
        weightrows.append(f"| {k} | {w['old_bank'][k]} | {w['new_bank'][k]} | {f(mult)} |")
    text=r"""# Origin101 연구 결과 — native metacontrol와 guard 보존형 retention

2026-12-01, Asia/Seoul. 이 보고서는 Origin100에서 이어진 한 번의 이론10단계·코딩10단계 연구 사이클을 정리한다. 단계별 source/evidence/weight identity와 게시·백업 기록은 STAGES101.jsonl, PUBLICATION_PREVIOUS101.jsonl 및 RUN/최종 검증 receipt에 있다.

## 핵심 결과

**동결된 Bayesian readout을 실제 Rust root 경로로 옮겼고, 실패했던 discount 정책의 guard를 분리한 H50를 구현했다.** 같은 모델·같은 규칙의 대국을 사용했다. 이미 있던 small NN의 가중치, Rapfi/Stockfish/GNU Go/MoHex 자산과 평가기를 양측에서 동일하게 유지했다.

"""
    text+=f"총 **{total:,}국, {moves:,}수, {calls:,}회 경기 평가 호출**을 실행하고 수순·종료·호출량을 감사했다. 실제 종결은 **{792+m['total_terminal']:,}국**, 사전 horizon에 따른 체스 censor는 **{m['total_censored']}국**이다. 추가 root 진단은 별도로 기록하며 승패 표본으로 세지 않는다.\n\n"
    text+=r"""Native combined path는 historical-active 상태의 paired CPU를 약33–35% 줄였다. H50는 Rapfi와 다른7개 조건에서 관측된 D50 경로의 불필요한 호출을 회수했다. H50−D100의 효용은 게임에 따라 달랐고, 일부 Hex 조건에서는 나빴다. 따라서 native port의 구현 성과와 H50의 조건부 비용 성과를 보존하되 정책을 전역 기본값으로 승격하지 않는다.

전체 source·실제 테스트·독립 검토는 [NATIVE_IMPLEMENTATION101.md](NATIVE_IMPLEMENTATION101.md), [REVIEW_CODE101.md](REVIEW_CODE101.md)에 연결되어 있다. 아래의 derived, numerically checked, implementation-verified와 미완료 범위를 구분한다.

## 1. 입력 자료와 평가 계약

Origin100의4078개 고유 context/213개 학습 family에서 만들어진 NN_MODELS100을 그대로 사용했다. 제공된 MQFT/Quartz handoff 자료의 계보와 hash는 INTAKE101/REUSE101 및 Origin100 provenance에 유지했다. 이번에는 그 자료를 재계산의 근거와 미사용 영역 식별에 재사용했고, 옛 승패를 새로운 likelihood로 다시 세지 않았다.

NN 조건은 기존 **7×7, 승리 길이4** 벤치마크다. Rapfi는 기존15×15 freestyle 조건이다. NN은 checkpoint41/101/211의 동일한 모델이 Quartz와 B32 MCTS 양측을 담당한다. Rapfi는 동일한 외부 평가기를 쓰는 Quartz와 B128 MCTS를 비교한다. 다른 게임의 후보도 동일 evaluator의 B32와 대국한다.

NN의24개 새 family는 early8, mid8, 의도적으로 immediate-win을 둔 proof8이다. Primary는 early+mid16이며, proof8은 별도 구조 검증이다. 각 후보의 primary96국은16family×3checkpoint×2역할이다. Checkpoint와 역할은 family 안의 반복이며 독립 표본 수를96으로 부풀리지 않는다. Mid strata에서 자연스럽게 쉬운 root가 나와도 사후 제외하지 않았다.

Rapfi는16family, 후보별32국이다. 다른7개 게임·크기·평가기 조건은 각각8family와72국을 사용했다. Hex5/7의 rollout/MoHex 쌍은 같은 family를 공유하며 분석을 분리했다. 전체 계획에는 baseline selfmirror144국과 후보 대국1152국이 들어 있다. Selfmirror 한 physical game의 두 logical role은 payoff가 정확히 상쇄되고, own cost는 total cost의 절반이다.

효용은 \(U=Y-\lambda C\), \(Y\in\{-1,0,1\}\), \(C\)는 해당 좌석의 physical evaluator calls이다. \(\lambda_{\rm NN}=0.01\), \(\lambda_{\rm Rapfi}=0.002\), 다른 게임은0.01로 결과 전에 고정했다. CPU, wall time, 호출량과 payoff를 별도 기록한다. 서로 다른 엔진의 한 호출을 같은 wall cost로 간주하지 않는다.

## 2. 실제로 유도하고 코드에 연결한 명제

### A. 목표 함수를 먼저 scalar head로 컴파일 — derived

기존 두 출력 target은 \((\Delta Y,\Delta C/16)\)이고 \(v=(1,-0.16)^\top\)이다. 따라서 normalized target에 대한 선형 functional이 실제 \(\Delta Y-0.01\Delta C\)를 준다. Frozen 계수와 covariance에 대해

\[
\beta=Mv,\qquad \rho=v^\top S_{\rm gate}v,\qquad
\mu_a=d_a^\top\beta,\qquad
\sigma_a^2=\max(0,\rho\,d_a^\top P d_a),
\quad d_a=x_a-x_b.
\]

이를 매번 두 출력으로 재구성하는 대신 한 번 projection했다. PAID_PRIOR에서 출력에 영향을 주지 않던 auxiliary 계산을 제거했다. PC_ADD/PC_JOINT의 auxiliary는 초기 k=0 snapshot에 대한 정의를 보존했다. Production 배열을 임의로 대칭화하지 않았다.

수학적 covariance 해석에는 대칭부분이 필요하다. 독립 exact LDLᵀ 검산에서12head의 관련 대칭 행렬248pivot이 모두 양수였고, raw P/S의 미세 비대칭과 그 의미는 R06에서 수정해 기록했다.

### B. 구간 nesting으로 guard를 보존한 retention — derived

고정된 root에서 \(n\ge0,\ |w|\le n,\ k>0,\ 0\le\delta\le1\)라 하자. 추가 k개 관측이 각각 \([-1,1]\) 범위에 있을 때 가능한 retained mean 구간은

\[
L_\delta=\frac{\delta w-k}{\delta n+k},\qquad
U_\delta=\frac{\delta w+k}{\delta n+k}.
\]

이는 deterministic bounded-return 구간이며 자동으로 Bayesian 신뢰구간이 되는 것은 아니다. 미분하면

\[
\frac{\partial L_\delta}{\partial\delta}
=\frac{k(w+n)}{(\delta n+k)^2}\ge0,\qquad
\frac{\partial U_\delta}{\partial\delta}
=\frac{k(w-n)}{(\delta n+k)^2}\le0.
\]

같은 per-action clamp를 고정하면 단조성이 유지된다. 따라서 같은 root/incumbent/pool/k/threshold에서는 \(\mathrm{Guard}_\delta\Rightarrow\mathrm{Guard}_1\)이다. 서로 다른 action별 고정 clamp도 허용한다.

H50의 정책은 guard에 \(\delta_g=1\), 실제 구매 뒤 추천에 \(\delta_r=0.5\)를 사용한다. Guard가 성립하면 incumbent을 그대로 반환한다. 아니면 동일한 forced pair batch를 구매한 후 retained readout을 사용한다. 기존 resident100 API에서 guard_delta를 생략하면 이전 동작을 보존한다.

이 명제는 동일한 tree/cache/RNG와 delta에 독립적인 forced batch를 전제한 **동일 상태의 구매 판단**에 관한 것이다. 전체 대국의 비용이나 승패를 보장하지 않으며, H50를 전역 delta=.5 추천의 인증으로 해석하지 않는다.

### C. Robust readout과 계산 생략 — derived, numerically checked

대칭 PSD covariance에 대해 \(BB^\top=\rho\,\operatorname{sym}(P)\)이고 \(\Theta=\{\beta+Bz:\|z\|_2\le1\}\)이면

\[
\min_{\theta\in\Theta}d_a^\top\theta
=d_a^\top\beta-\sqrt{\rho\,d_a^\top\operatorname{sym}(P)d_a}.
\]

LCB는 고정된 coefficient uncertainty set에 대한 pure-action robust advantage다. Base action은 \(d_b=0\)이므로, 이 surrogate set 안에서 robust score를 최대화하는 선택은 base의0을 유지할 수 있다. 실제 게임 payoff에 대한 적용에는 true utility와 이 surrogate set의 연결이 추가로 필요하다. Game-tree minimax나 통계적 coverage의 증명은 여기에서 나오지 않는다. ENTROPIC의 variance penalty에도 같은 ellipsoid support 해석을 붙이지 않았다.

Penalty가 음수가 아니므로 score의 upper bound는 mean이다. Python round12와 base/action tie까지 포함한 upper key가 현재 최선보다 클 수 없으면 quadratic을 건너뛸 수 있다. Historical non-base 후보2789개/head에서2303/2414/2413개의 quadratic을 생략했고, 유한 workload의 선택 불일치는0이었다.

Native와 실제 Python 산술 사이의 보편적 동일성을 이 실수 산술 명제만으로 주장하지 않는다. Near-tie/GEOM 경계는 reference fallback으로 연결했다. 현재1e-10 guard는 검증된 workload의 safeguard이며, actual Python score를 포함하는 uniform outward enclosure는 미완료다.

자세한 유도, 전제, 반례와 독립 검산은 [THEORY101.md](THEORY101.md), [REVIEW_THEORY101.md](REVIEW_THEORY101.md), [R06_RESPONSE101.md](R06_RESPONSE101.md)에 있다.

## 3. 구현과 실제 검증 — implementation-verified

수정한 production Rust 경로는 k47_nn.rs, 신규 readout101.rs, four_axis.rs, rapfi_k36.rs, quartz_multigame_decomp.rs다. 원래 MCTS/evaluator 경로와 별도 root controller의 경계는 유지했다. Native wrapper는 proof bypass, safe n=0 후보, GEOM stop, 초기/current feature 구분, cache keys/hits와 physical call accounting을 검사한다.

기존 binary가 새 API를 거부하는 실제 red receipt를 보존한 뒤 구현했다. Release build와31개 focused Rust regression이 통과했다. Historical683occurrence를253개의(seed,history)로 묶어3head를 검사했다:759Python reference,759native compact,759native audit,228full-variance control,9forced-reference control. 선택된 score 최대 차이는2.0816681711721685e-16이며, move/stopping/visits/cache/path 불일치는0이었다. 별도12개 synthetic query에서6개 GEOM_REFERENCE fallback도 실행했다.

Fresh NN154active root/163stage를 저장된 full snapshot에서 다시 계산했고 모두 일치했다. 이 실제 trajectory들의 stopped stage는0또는1이었다. 단계2/4를 실제 NN trajectory로 전부 검증했다는 주장은 하지 않는다.

Main preflight는10개의 old-root query다. Generic preflight168query/5468calls는 이미 계획된 새 root14개에 대한 root-only diagnostics였다. C06의 old-root 표기 오류는 독립 검토 후 provenance correction으로 고쳤으며, frozen source/plan/data는 보존했다. Fresh completed game은 preflight에 없고, 모델 fitting이나 family 선택을 그 결과로 변경하지 않았다.

## 4. NN·Rapfi의 새 대국 결과

| Lane | 후보 | 승 / 무 / 패 | Score | Own calls/게임 |
|---|---|---:|---:|---:|
"""
    text+="\n".join(mainrows)
    text+=r"""

NN PAID의 추가1승은 **family7, checkpoint211**에서 나왔고 세 head가 공유한다. PC_ADD의 추가 payoff/call 이득은0이었다. PC_JOINT는 추가 payoff 없이 primary96국 전체에서1회 더 호출했다. Primary 중 early에서는 PAID 계열48/48, GEOM47/48이었고, mid에서는 모두24/48이었다. Proof8family는 별도 zero-call 구조 증거다.

특히 active154root 중145개는stage0,9개는stage1이며, 둘 이상의 root edge를 실제 관측한 active root가 없었다. 현재 NN 데이터가 지지하는 내용은 cheap-prior readout과 구현 비용 개선이다. 정보 구매 이후 여러 분기를 비교하는 metasearch, 예측오차와 interaction의 추가 이득은 아직 식별되지 않았다.

Rapfi H50−D100의 \(\Delta U=0.2346875\), family BB95%구간은[0.0206439,0.5281141]이다. H50−D50는 같은 payoff를 유지했고 \(\Delta U=0.0070625\), 구간[0.00311085,0.01231905]이다. 후자는32쌍의 전체 terminal history/winner가 같은 상태에서113physical calls를 절약한 결과다. H50의 arena CPU는 D50보다 평균19.689ms/게임 높았으므로, 이를 CPU 개선으로 읽지 않는다.

모든 BB 구간은 사전 고정한8192개의 공통 family Dirichlet 가중치로 계산했다. 한 positive family와15zero family에 대한 BB \(P(\Delta>0)=1\)은 empirical support의 성질이다. 미관측 family에서도 개선이 확실하다는 뜻으로 쓰지 않는다.

## 5. 다른 게임의 결과

각 lane은8family·72physical games이며, 아래 W/D/L/C는 H50 후보16국의 결과다. 마지막 열은 H50−D100의 family BB 외측95%구간이다. Chess의 mean interval은 미관측 payoff를 포함한다.

| 조건 | 전체 경기 | H50 W/D/L/C | 평균 ΔU 범위 | BB95% 외측 구간 |
|---|---:|---:|---:|---:|
"""
    text+="\n".join(multirows)
    text+=r"""

H50와 D50의112대응 쌍은 기록된 history와 terminal/censor/return tuple이 같았고, H50가246calls를 절약했다. 절약은 Chess21, Go5 28, Go9 156, Hex5 rollout11, Hex5 MoHex8, Hex7 rollout14, Hex7 MoHex8이다. 검열 이후의 미관측 continuation payoff를 상쇄하지 않았고, 이 보조 trajectory 비교를 추가 독립 sample이나 weight likelihood로 세지 않았다.

H50−D100은 Hex5 rollout, Hex7 rollout, Hex7 MoHex에서 불리했다. 실패한 D50의 비용 요소를 고치는 데는 성공했지만 readout의 game dependence는 남아 있다. Go9의 H50−D100 mean은−0.001875이고 불확실성 구간이0을 포함한다. BROAD4−D100은 Go9에서+2.793125, BB95%[0.465165,5.031417]였으나 Chess에서는 불리했다. 어떤 한 정책도 전체 evaluator/game의 기본값으로 선택하지 않았다.

Chess 후보들의 종결된 대국은 무승부였고 KRK 쪽 censor가 남았다. 비용 효용의 양의 값을 체스 승리 능력 개선으로 해석하지 않는다. 13censor를 제외하거나 draw로 채우지 않고 계획된 모든 family를 유지했다.

## 6. Native 비용 측정

대국이 모두 끝난 뒤112fixed context×3head×4runtimepath×2repeat, 총2688query를 직렬 실행했다. 측정 구간의 physical NN calls는2568이며, warmup/model startup은 별도로 저장했다. 모든 matched move/cap/visits/calls/path/cache signature가 일치했다.

다음 평균 CPU는 query별 기술통계이고, paired ratio와 구간은 family 평균에 같은 Dirichlet 가중치를 주어 계산했다. Historical-active76context는9family, fresh-early12context는4family다. CPU에는 Python process와 native child 및 NN callback이 포함된다.

| Stratum | Head | Family | Python CPU ms | Native CPU ms | Native/Python | 95% ratio 구간 |
|---|---|---:|---:|---:|---:|---:|
"""
    text+="\n".join(timerows)
    text+=r"""

Combined native path의 비용 개선은 확인했다. 계산한 quadratic 수의82–87% 감소를 전체 CPU 감소율로 제시하지 않는다. Historical-active에서 lazy/full의 세 구간은 모두1을 포함한다. Fresh-early에서는 PAID/ADD가 각각0.98929/0.95782의 작은 개선을 보였지만 PC_JOINT는1을 포함한다. Screening만의 일관된 end-to-end 기여는 workload/head에 따라 달랐다. Fresh mid/proof의 bypass 시간은 active readout 성능과 분리한다.

독립 심사가 측정 전에 Python full receipt와 native compact receipt의 paths 위치 차이를 찾았다. timing_adapter101은 원래 CPU/wall 기록이 끝난 뒤 반환된 receipt의 경로 표현만 정규화한다. Frozen timing source/plan은 보존했고, adapter와 실제 cap1/proof selftest identity를 TIMING101에 포함했다.

[ TIMING_REPORT101.md ](TIMING_REPORT101.md), [TIMING101.json](TIMING101.json)에 전체 strata, full/lazy/reference control, bytes와 operation counts가 있다.

## 7. MathHarness에 반영한 결과

Prospective family evidence를 한 번만 적용했다. Bayesian bootstrap과 별개인 탐색 proposal update는

\[
m_g'=m_g\exp\!\left[
\operatorname{clip}\!\left(\frac{n}{n+8}\frac{\overline{\Delta U}}{0.10},-1,1\right)
\right].
\]

PAID_ALL은 PAID−GEOM, PREDCODING은 ADD−PAID, INTERACTION은 JOINT−ADD, GUARD_REUSE는 Rapfi H50−D50의16family 차이를 받았다. 다른 게임의 proposal은 lane별 D100 대조와 censor bounds의0에 가장 가까운 endpoint를 사용했다. 게임 간 pooling이나 Hex evaluator 쌍의 독립 표본 중복을 하지 않았다.

R08의 GUARD_REUSE 초기값은 inherited CORE raw mass에서 가져온 구조 prior이며 independent observation은0이었다. 다음 표는 C06→갱신 후의16384integer bank와 이번 fresh-data raw-mass multiplier다. 직접 evidence가 없는 gene의 integer bank도 전체 정규화 때문에 달라진다.

| Gene | 갱신 전 bank | 갱신 후 bank | Fresh raw-mass 배율 |
|---|---:|---:|---:|
"""
    text+="\n".join(weightrows)
    text+=r"""

13token의 총합은16384다. 이전12gene, 비활성 정책, 실패 결과와 old proposal은 보존했다. Native timing은 measured_cost101에 zero independent-strength observations로 기록했고 승패 업데이트를 다시 하지 않았다. Frozen NN/controller coefficient의 refit도 없었다. 이 가중치는 다음 탐색 우선순위이며 best-policy posterior 확률은 아니다. 각 R/C stage는 당시 evidence count, raw mass, bank와 근거를 별도 snapshot으로 남긴다.

## 8. Drift watchdog과 인지·통계물리 프레임

원 repo의 세 Git blob을 실제 읽고 hash를 비교했다:15f3a198의 QUARTZ_THEORY,3bcaa435의 legacy PRD,7241ad0c의 THESIS. 별도 metacontroller가 MCTS의 계산 구매·중단·추천을 조절하고 비용당 decision-loss 감소를 목표로 한다는 동기는 유지했다. Native화는 이 경계를 제거하지 않았고, evaluator를 새로 강하게 만들어 비교 결과를 바꾸지 않았다.

Statistical-physics framing은 bounded computation, entropy/information observables, robust uncertainty와 tempered proposal로 유지한다. 이 명칭 자체를 물리적 메커니즘의 증거로 취급하지 않는다. PC_ADD의 예측오차와 PC_JOINT의 동일 변수 교차항을 구체적 phenotype으로 시험했고, 추가 이득이 없는 결과도 남겼다. PC_JOINT를 IIT Phi나 생물학적 FEP의 검증으로 부르지 않는다.

원래 zero-tunable aspiration, 단일 원리의 완전한 통합, A1/P2의 budget-normalized 비열등성, 사람 GM signature의 double pattern과 uniform FP certificate는 아직 미완료다. 이번 baseline MCTS 비교와 CPU 개선을 그 목표의 달성으로 바꾸지 않았다. 새 virtual-loss/thread controller도 이번 산출물에 포함하지 않는다. 상세 대응은 [DRIFT101.md](DRIFT101.md)에 있다.

## 9. 실패·수정·검증 범위

- R06: raw covariance의 정확한 대칭성 표현과 실제 Python score enclosure의 범위를 고쳤다. 이는 수학적 진술의 정밀화이며 원래 검산 source/hash를 보존했다.
- Native build: patch anchor가 다른 parser를 가리킨 compiler failure를 보존하고 올바른 origin65 경로에 한정해 수정했다. 최종 release/실제 parity/CI Rust가 통과했다.
- Generic plan: Torch가 없는 OpenSpiel 환경에 Rapfi dependency를 eager-import하던 문제를 lazy import로 고쳤다. 평가 환경을 임의 설치·교체하지 않았다.
- Main audit: Torch 가상 module의 상대 경로를 project source로 취급하는 출처 수집 문제가 있었다. 같은 frozen audit를 절대 경로로, RUN 디렉터리에서 실행해 복구했다. 통계식·데이터·source freeze는 바꾸지 않았다.
- Timing: 독립 심사가 full/compact path 위치 차이를 찾았다. 기록 표현 adapter로 해결하고 actual path equality를 검사했다. 별도 selftest의 proof cap0 기대는 실제 cap4/visits0을 확인하여 visits 기준으로 수정했다.
- Generic preflight의 old-root 표기는 prospective root-only diagnostic으로 정정했다. 실제 게임·학습 데이터의 분류나 outcome selection은 변하지 않았다.

GitHub C06 run46549022940에서 full cargo test --release와 real-loop smoke가 성공했다. **전체 CI는 failure**다. Python job은 Ruff formatting에서 exit2로 끝나 pytest가 실행되지 않았다.1645would-format 중19개가 이 cycle 파일이고1626개는 이전 파일이다. 두 기존 parse error도 기록했다. Frozen archive를 무단 재포맷하거나 CI 제외로 해결했다고 주장하지 않는다. [CI_STATUS101.json](CI_STATUS101.json)이 해당 commit과 실제 job log를 연결한다.

## 10. 게시·백업·재현

모든 단계는 연구 branch에 commit/push하고 원격 head를 확인한다. 단계마다 cumulative incremental git bundle을 검증하고 RUN 파일을 hash-copy한다. 새 bundle 검증과 ancestry 확인 뒤 이전 **같은 cycle의 중복 bundle**만 제거한다. Origin100/base history와 고유 ZIP·원자료는 유지한다. Dropbox 경로의 로컬 bytes를 검증했으며 cloud sync 완료를 주장하지 않는다.

단계별 기록은 [STAGES101.jsonl](STAGES101.jsonl), 최신 source/engine locks는 [BINARY101.json](BINARY101.json), [ARENA_FREEZE101.json](ARENA_FREEZE101.json), [MULTIFREEZE101.json](MULTIFREEZE101.json)에 있다. C10 이후 finalize101이20commit/stage, historical evidence와 weight hash, frozen assets,1296games,2688timingqueries,13tokenbank,remoteHEAD와 최종 backup bytes를 확인하고 RUN/FINAL_VERIFICATION101.json 및 backup 경로에 검증 receipt를 남긴다.

현재 연구 데이터는 사용자 환경의 아래 경로에 있다.

- Repo: /home/cosmosapjw/quantum/research/quartz_multigame_decomp_20261130
- Raw/result: /home/cosmosapjw/quantum/research/quartz_origin101_native_run_20261201
- Backup: /home/cosmosapjw/Dropbox/personal_projects/quartz_origin101_native_backups
- Branch: research/quartz-origin101-native-20261201

Source와 요약은 Git에 게시하고 raw/engine/model identity는 locks로 연결한다. 재현에는 locks가 지정하는 원자료·기존 engine/model assets가 필요하다. Main audit는 RUN을 working directory로 하고 repo의 audit_main101.py를 절대 경로로 호출한다. 기존 completed arena를 다시 strength sample로 세지 않는다.

## 11. 다음 단계

구체적인 다음 구현은 [NEXT101.md](NEXT101.md)에 있다. 우선순위는 실제 pair-query가 필요한 NN strata와 정보행동을 만들고, 그 위에서 prediction-error와 joint interaction을 순차 ablation하는 것이다. H50는 guard/receipt 공통 계산을 줄여 physical-call 절감이 CPU에서도 남는지 별도로 측정한다. Go9의 긴 앞선 국면은 다음 계획부터 family 단위 shard를 더 세분화한다. 결과를 보고 실행 중의 budget/horizon을 바꾸지 않는다.

이번 cycle 이후의 Origin102는 이 보고서에서 자동 실행하지 않았다.

## 12. 원문 문헌과 적용 범위

- [Tuisov, Search as Computation Allocation, arXiv v1, 2026-07-30](https://arxiv.org/html/2607.27871v1): terminal decision loss와 computation value를 정보량과 구분하는 최신 문맥. Preprint의 model assumptions를 Quartz의 deterministic visit count에 자동 대입하지 않았다.
- [Sezener & Dayan, Static and Dynamic Values of Computation in MCTS, UAI2020](https://proceedings.mlr.press/v124/sezener20a.html): Bayesian metalevel target과 continuation의 명시. 단순 visit를 IID epistemic sample size로 읽지 않는 근거다.
- [Goldfarb & Iyengar, Robust Portfolio Selection Problems, 2003](https://pubsonline.informs.org/doi/10.1287/moor.28.1.1.14260): ellipsoid robust optimization의 수학적 배경. 여기의 controller support identity는 직접 유도했고, 원 문헌의 통계적 confidence를 옮기지 않았다.
- [Dao & Peter, Boosting MCTS with Free Energy Minimization, 2025](https://arxiv.org/abs/2501.13083): FEP/active-inference MCTS 비교 문헌. 생성모델·reward/information 부호를 선언한 범위에서 참고했다.
- [Monte-Carlo Tree Search with Uncertainty Propagation via Optimal Transport, ICML2025](https://proceedings.mlr.press/v267/dam25c.html): uncertainty backup의 대안. 이번 frozen native port에서는 기존 backup을 보존했고 별도 정책 후보로 남겼다.

Exa/SciSpace/Parallel 탐색·원문 확인, Wolfram 계산 결과와 source-to-claim map은 [LITERATURE101.json](LITERATURE101.json)과 RUN/theory101의 raw 기록에 있다.
"""
    (D/"REPORT101.md").write_text(text)
    print("REPORT101",len(text),sha(D/"REPORT101.md"),flush=True)

if __name__=="__main__":main()
