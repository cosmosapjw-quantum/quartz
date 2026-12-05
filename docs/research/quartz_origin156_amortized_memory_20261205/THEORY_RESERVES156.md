# Origin156 coding reserves C07–C10

이 문서는 현재 생산 경로를 바꾸지 않는 네 가지 예비 구성요소를 다룬다. 각 구성요소에 대해 정의, 유도, 실행 형식, 유한 검산과 적용 범위를 고정했다. 명제의 근거 상태는 **derived**, Python Fraction 실행 증거는 **implementation-verified**, Quartz 성능 효과는 **unresolved**다. 이 수학 자체의 세계 최초 신규성은 주장하지 않는다.

Root가 보고한 기존 Quartz corpus 검토 범위에서 Shapley 비용 분해, 두 모드 Hankel 하한, affine-monoid 구간 합성, affine dependence에 의한 convex-support 축소가 이번 단계의 새 구성 후보다. 이 담당자는 별도의 전수 corpus 검색을 수행했다고 주장하지 않는다. 기존 Neyman allocation과 directed asymmetric lag는 새 후보로 재계상하지 않는다. 과거154 R08의 trace decomposition 표현과 여기의 구간 합성 알고리즘도 구분한다.

실행 코드는 reserve156.py, 실제 출력은 results.json이다. 모든 예제의 수는 유리수로 보존된다. float나 bool 입력은 거부하며, 문자열 "0.1"은 정확히 1/10으로 해석한다. 새 native query, 게임, 신경망 fit과 생산 알고리즘 변경은 모두0이다.

## C07. 두 구성요소의 전체 비용 귀속

### 정의와 전제

동일한 사전 고정 조건에서 얻은 네 전체 비용을 C_ij≥0로 둔다. 첫 index는 model binding, 둘째는 gate binding의 유무다. 비용에는 process 시작, open/bind, 모든 warmup과 실제 query, close/destruction, client 비용을 중복 없이 포함해야 한다. 이미 전체 비용에 들어간 gate/bind 진단 timer를 다시 더하지 않는다. 여기서는 네 비용을 주어진 관측표로 취급한다.

양수가 비용 절약을 뜻하도록

\[
\phi_m=\frac12[(C_{00}-C_{10})+(C_{01}-C_{11})],
\qquad
\phi_g=\frac12[(C_{00}-C_{01})+(C_{10}-C_{11})]
\]

로 정의한다. 첫 항은 해당 요소를 먼저 켠 경우, 둘째 항은 다른 요소를 켠 뒤 추가한 경우의 marginal saving이다. 가능한 두 순서를 같은 가중치로 평균한다.

### 명제와 유도

\[
\begin{aligned}
2(\phi_m+\phi_g)
&=2C_{00}-C_{10}+C_{01}-2C_{11}-C_{01}+C_{10}\\
&=2(C_{00}-C_{11}),
\end{aligned}
\]

따라서 \(\phi_m+\phi_g=C_{00}-C_{11}\)가 정확히 성립한다. 두 요소를 교환하면 두 귀속값이 교환된다. model이 어느 gate 조건에서도 비용을 바꾸지 않는 경우 두 model marginal이0이므로 \(\phi_m=0\)이다.

비용 interaction을 \(I=C_{00}-C_{10}-C_{01}+C_{11}\)로 두면

\[
\phi_m=C_{00}-C_{10}-I/2,\qquad
\phi_g=C_{00}-C_{01}-I/2.
\]

이 식은 interaction을 두 요소에 반씩 배분한다. 모든 marginal이 양수일 필요는 없다.

### 실행 증거와 첫 연결점

shapley_two_costs는 네 정확한 비용, 두 귀속값, 합, interaction과 순서별 marginal을 반환한다. 구성 예제 \((C_{00},C_{10},C_{01},C_{11})=(100,80,90,60)\)에서는 \((\phi_m,\phi_g)=(25,15)\), 총절약40이다. \((100,120,80,110)\)에서는 model 귀속−25, gate 귀속15, 합−10이다. 불리한 구성요소의 비용을0으로 자르지 않는다. 비용값 \(\{0,1,7,25\}\)의256개 표에서 정확한 합과 교환 대칭성을 검산했고, dummy 구성요소도 확인했다.

첫 적용 대상은 Origin156의 보존된 full-process 비용 행으로 만든 matched 2×2 표다. 같은 lane/root/context/seed와 전체 비용 범위가 먼저 고정되어야 한다. 현재 factorial의 C00을 legacy155로 잡으면 version/bookkeeping 차이까지 포함되므로 순수한 binding 구성요소 효과로 해석할 수 없다. 반복 측정의 불확실성도 원래의 matched unit으로 전파해야 한다.

**한계:** 이 귀속은 네 측정값에 대한 정확한 계산이다. 인과 기전의 증명, 독립 반사실의 관측, 비용과 승률의 동시 개선, equal-compute 비교를 제공하지 않는다. results.json의 표는 구성 예제이며 실제 Quartz 비용으로 표시하지 않는다.

## C08. 두 시간척도의 Hankel 하한

### 정의와 인덱스

영 초기조건의 유한 차원 scalar-input/scalar-output LTI realization에서 dynamic Markov sequence를 \(h_k=CA^kB\), \(k\ge0\)로 정의한다. 표준식 \(x_{t+1}=Ax_t+Bu_t,\ y_t=Cx_t+Du_t\)의 독립적인 직접 전달항 \(D\)는 이 \(h_0\)에 포함하지 않는다.

두 모드

\[
h_k=a\lambda_1^k+b\lambda_2^k
\]

를 갖는 경우 다음2×2 행렬을 고려한다.

\[
H_0=
\begin{pmatrix}
h_0&h_1\\
h_1&h_2
\end{pmatrix}.
\]

### 명제와 유도

\[
\begin{aligned}
\det H_0
&=(a+b)(a\lambda_1^2+b\lambda_2^2)
 -(a\lambda_1+b\lambda_2)^2\\
&=ab(\lambda_1^2+\lambda_2^2-2\lambda_1\lambda_2)\\
&=ab(\lambda_1-\lambda_2)^2.
\end{aligned}
\]

한 개의 scalar dynamic state에서는 \(A=\lambda\)이고 \(h_k=(CB)\lambda^k\)다. 따라서 \(h_0h_2-h_1^2=0\)이다. \(ab\ne0,\lambda_1\ne\lambda_2\)일 때 위 dynamic sequence를 한 개의 scalar LTI state로 정확하게 실현할 수 없다. 반대로

\[
A=\operatorname{diag}(\lambda_1,\lambda_2),\quad
B=(1,1)^T,\quad C=(a,b)
\]

는 주어진 수열을 실현하므로, 이 가정 아래 필요한 dynamic state 차원은 정확히2다.

직접 전달항을 임의로 허용하는 일반 impulse indexing에는 한 가지 추가 구분이 필요하다. 첫 항을 직접 전달로 분리한 뒤 tail Hankel은

\[
\det H_1=h_1h_3-h_2^2
=ab\lambda_1\lambda_2(\lambda_1-\lambda_2)^2.
\]

따라서 \(\lambda_1\lambda_2\ne0\)이면 임의의 직접 전달항을 허용해도 scalar dynamic state 하나로 tail을 실현할 수 없다. 한 모드가0이면 그 모드는 첫 항에만 나타날 수 있어 이 강화된 결론을 그대로 적용하지 않는다.

또한 모든 \(k\ge0\)에 대해

\[
h_{k+2}=(\lambda_1+\lambda_2)h_{k+1}
-\lambda_1\lambda_2h_k
\]

이므로 두 상태의 recurrence와 impulse 형식이 일치한다.

### 실행 증거와 첫 연결점

\(a=2/3,b=3/5,\lambda_1=1/2,\lambda_2=9/10\)에서 \(\det H_0=8/125\), \(\det H_1=18/625\)다. hankel_two_mode가 두 행렬식과2차 recurrence를 정확하게 확인한다. 계수 \(a,b\in\{-1,0,1\}\), 모드 \(\lambda_i\in\{0,1/2,9/10\}\)의81개 경우를 검산했다. 별도의 유한 입력열에 대해서는 두 recurrence state의 출력과 impulse convolution을 직접 대조했다. \((a,b,\lambda_1,\lambda_2)=(1,1,0,1/2)\)는 \(H_0\) 행렬식이0이 아니지만 tail 행렬식은0인 경계 예제다.

Quartz에서는 두 decay의 정보를 단일 EWMA로 줄이는 후보를 검토할 때, 먼저 고정된 linear readout과 외생 입력열이라는 제한 안에서 식별성을 검사하는 도구가 된다. 실제 두 pair drive를 같은 입력으로 제한한 부분 문제에서도 이 하한을 관측할 수 있다.

**한계:** 실제 gate는 nonlinear하며 입력과 CPU feedback도 내생적이다. 이 명제는 임의의 nonlinear/time-varying 한 상태 encoding, 유한 horizon lookup, 다른12개 관측 feature의 정보 활용을 배제하지 않는다. 두 trace가 실제 학습·게임 성능에 필요하다는 경험적 결론도 아니다.

## C09. 순서를 보존하는 affine trace 구간 합성

### 정의와 명제

고정된 관측 drive \(u_k\)에 대한 한 채널의 갱신을

\[
q_{k+1}=a_kq_k+b_k,\qquad b_k=(1-a_k)u_k
\]

로 쓰고, 변환을 \((a,b):q\mapsto aq+b\)로 표현한다. 나중 변환2가 이전 변환1 뒤에 적용될 때

\[
(a_2,b_2)\circ(a_1,b_1)
=(a_2a_1,\ a_2b_1+b_2).
\]

항등원은 \((1,0)\)이다. 세 변환의 어느 괄호 배치에서도

\[
(a_3a_2a_1,\ a_3a_2b_1+a_3b_2+b_3)
\]

를 얻으므로 정확한 유리수·실수 연산에서 결합법칙이 성립한다. 따라서 시간 순서를 보존하면 순차 결합, 구간별 결합, balanced tree 결합은 같은 최종 affine map이다.

가환법칙은 일반적으로 성립하지 않는다. 예를 들어 \(f=(1/2,1/2)\), \(g=(9/10,0)\)이면

\[
g\circ f=(9/20,9/20),\qquad f\circ g=(9/20,1/2).
\]

두 예제 모두 \(0\le a\le1, |u|\le1\)의 bounded trace update에서 나온다. 괄호 재배치는 허용되지만 시간 순서의 교환은 허용되지 않는다.

### 실행 증거와 첫 연결점

Affine, compose, compose_sequence, compose_balanced, affine_replay가 각각 단일 변환, 순서 있는 합성, 순차·balanced 합성, 모든 중간 상태의 정확한 replay를 구현한다.100개의 rational triple에서 두 괄호 배치와 좌우 항등원을 검산했다.

Origin156의 두 decay \(1/2,9/10\)와 정해진12개의 관측 row로부터 softsign pair drive를 구성했다. 각 채널에서 순차 replay,4개씩 묶은 구간 합성, balanced 합성의 최종 map과 state가 정확히 일치한다. softsign은 \(z=x/(1+|x|)\)이고 drive는 한 pair의 \(z_i z_j\)다.

첫 연결점은 과거에 실제 관측된 drive를 고정한 offline replay와 구간 경계 검증이다. 이때 입력열 identity와 순서를 함께 보존해야 한다. 중간 gate 결정이 필요하면 각 prefix 또는 원래의 중간 state를 재구성해야 한다.

**한계:** Fraction의 결합법칙은 native IEEE 연산의 괄호 재배치에 대한 bitwise equivalence가 아니다. 현재 CPU 경과시간, trace와 gate 결정이 미래 입력을 바꾸는 online feedback을 이 식만으로 합칠 수 없다. 실제 query를 생략하거나 native 실행이 빨라진다는 결론도 없다.

## C10. Affine metadata의 convex support 축소

### 정의와 전제

metadata 점 \(x_i\in\mathbb{Q}^d\)와 \(w_i\ge0,\sum_iw_i=1\)이 주어졌다고 하자. 보존하려는 대상은

\[
\mu=\sum_iw_ix_i
\]

및 모든 affine observable의 가중 평균이다. 원래 node의 payload, origin-typed state identity, evaluator bytes, path context의 동등성은 전제하지 않는다. weight0인 점은 summary의 active support에서만 제외한다.

### 한 단계의 구성과 증명

양의 support 수 \(n>d+1\)이면 augmented matrix

\[
M=
\begin{pmatrix}
1&\cdots&1\\
x_1&\cdots&x_n
\end{pmatrix}
\]

는 열 수가 행 수보다 많으므로 영이 아닌 \(\alpha\in\ker M\)가 존재한다. 즉

\[
\sum_i\alpha_i=0,\qquad\sum_i\alpha_ix_i=0.
\]

\(\alpha\ne0\)이면서 합이0이므로 양수와 음수 성분이 모두 있다. 다음을 정의한다.

\[
t=\min_{\alpha_i>0}\frac{w_i}{\alpha_i}>0,\qquad
w_i'=w_i-t\alpha_i.
\]

\(\alpha_i>0\)이면 \(t\le w_i/\alpha_i\)이므로 \(w_i'\ge0\)다. \(\alpha_i\le0\)이면 \(w_i'\ge w_i>0\)다. 최소비를 달성한 index의 새 weight는0이므로 active support가 적어도 하나 감소한다. 동시에

\[
\sum_iw_i'=1-t\sum_i\alpha_i=1,\qquad
\sum_iw_i'x_i=\mu-t\sum_i\alpha_ix_i=\mu.
\]

매 단계 support가 엄격히 감소하므로 유한 번 후 \(d+1\)개 이하에 도달한다. 각 단계의 affine 평균 보존을 귀납적으로 연결하면 최종 평균도 원래 \(\mu\)다. 실제 affine rank가 낮을 때 더 작은 표현이 가능할 수 있으나 이 구현은 \(d+1\) 상한을 목표로 한다.

### Gaussian elimination 구현

null_vector는 augmented matrix를 Fraction으로 RREF에 가깝게 소거하고 하나의 free variable을1로 고정한다. pivot 성분은 해당 free column의 계수의 음수다. 반환 전에 원래 matrix와의 곱이 정확히0인지 검사한다.

compress_affine_metadata는 각 단계의 원래 index, weights_before, \(\alpha,t\), weights_after와 summary에서 제거된 index를 남긴다. 원래 점·weight·index 전체도 결과에 보존한다. 이 함수에는 payload 삭제나 state merge API가 없다. 단순 산술 연산 수는 한 소거 단계에서 대략 \(O((d+1)^2n)\)이고, 전체에서는 작은 유한 입력에 대한 prototype이다. Fraction 분자·분모의 bit growth는 별도 비용이며 생산용 효율성이 증명된 것은 아니다.

### 실행 증거와 보존되지 않는 양

150개의 유한 rational convex 입력을 \(d=0,\ldots,4\)에서 생성해 비음수성, weight 합1, 정확한 평균, support 상한, 엄격한 감소, 원래 입력 불변성을 확인했다. 중복·affine-dependent 점,0 weight,0차원 metadata도 포함한다. full-rank matrix의 nullspace 부재와 알려진 null vector도 별도로 확인했다.

1차원 점 \(0,1,2\)에 각각 \(1/3\)을 주면 \(\alpha=(1,-2,1)\), \(t=1/3\)을 선택할 수 있고 중앙 점1의 weight1로 줄어든다. 평균은1로 같지만

\[
E[x^2]_{\rm before}=5/3,\qquad E[x^2]_{\rm after}=1
\]

이다. 이 결과가 nonlinear utility 보존을 보장하지 않는 명시적 반례다. 별도의2차원 square+center 예제도 결과 파일에 있다.

첫 연결점은 deferred-node pool의 특정 affine metadata summary를 만드는 별도 reserve 연산이다. 원래 candidate와 payload는 provenance 및 재호출용 저장소에 유지해야 한다. 선택한 좌표의 affine 평균을 정확히 보존한다는 사실을 node identity, nonlinear future utility, retrieval 질, MCTS 정책의 동등성으로 확장하지 않는다.

## 재현과 단계별 게시 범위

전체 유한 검산:

    python origin156_build/reserve_agent/reserve156.py --output origin156_build/reserve_agent/results.json

각 단계만 다시 계산할 수도 있다.

    python reserve156.py --stage C07 --output C07_reserve.json
    python reserve156.py --stage C08 --output C08_reserve.json
    python reserve156.py --stage C09 --output C09_reserve.json
    python reserve156.py --stage C10 --output C10_reserve.json

현재 결과는 root가 C07–C10 checkpoint에 포함할 로컬 산출물이다. 이 담당자는 원격 게시, Git mutation, 실제 native/engine/fit 실행을 수행하지 않았다. 첫 실행에서 Python keyword class를 keyword argument로 사용한 SyntaxError가 있었고 realization_class로 수정한 뒤 전 검산이 통과했다. 이는 구현 문법 오류이며 이론 반례나 성능 실패로 재분류하지 않는다.
