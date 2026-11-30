# Origin94 다음 연구 인계

현재 사이클의 판정은 **COMPACT_GEOM / Q64 유지**, 신규 후보 승격 없음이다. 여기 적은 다음 연구는 제안 상태이며 실행하지 않았다. 전체 결과는 REPORT94.md, 수치와 범위는 INFERENCE94.md 및 SUMMARY94.json, 구현 독립 검토는 CODE_REVIEW94.md를 기준으로 한다.

## 다음에 구현할 핵심

다음 후보의 첫 목표는 자연적인 probe 노출에서 다음 세 양을 같은 확률법칙 아래 추정하는 것이다.

    p(I) = P(recommended move changes | I)
    m(I) = E[Delta Y - lambda Delta C_future | I, change]
    c(I) = E[additional physical root calls | I]
    value(I) = p(I)m(I) - lambda c(I).

베이지안 모델의 실제 의사결정량은 E[p*m - lambda*c | data]다. 사후 의존성이 있으면 E[p]E[m]으로 바꾸지 않는다. 같은 action일 때 continuation/reset/cache 조건이 다르면 unchanged 잔차도 명시적으로 넣는다. 현재 Rapfi TRAIN과 CAL에서 changed pair는 각각1개뿐이었으므로, conditional gain만 크게 학습하는 구조를 우선 교정한다.

## 실행 순서와 산출물

1. **새 context와 실행 디렉터리를 고정한다.** 이번에 수정·검증한 rapfi94_safe.py에서 시작한다. 기존 Origin94 plan/model/raw는 그대로 보존한다. checkpoint, NNUE, native binary, rule, root seed, physical price와 continuation mode를 새 context identity에 묶는다. 원래 A1/P2 평가가 목적이면 그 정확한 baseline과 비열등성 margin/검정 규칙도 이 단계에서 명시한다.

2. **자연 노출 ledger와 진단 enrichment를 구현한다.** 모든 eligible first-probe 노출에 변화 유무와 root 증분비용을 남긴다. 비싼 continuation은 예산 범위에서 표본화하되 표집확률을 기록한다. 변화된 경우만 모은 표본에서 자연 p를 추정하지 않는다. 쉬운 proof 종료가 많은 현재7x7K4 모집단과 별도 진단 모집단을 구분하고, 원래 모집단의 whole-game 확인을 유지한다.

3. **공동 hurdle posterior와 bounded acquisition 선택을 코드로 연결한다.** family 수준 부분 pooling 또는 공동 posterior draw로 p,m,c의 의존성을 보존한다. 이론의 단위·부호·zero-change 극한·같은-action cancellation·추가 root 비용을 executable fixture에 연결한다. Gaussian working approximation을 선택하면 그 근사를 명시하고, Student 지수모멘트를 정확한 entropic value처럼 사용하지 않는다.

4. **유용했던 약한 부모 요소를 조합한다.** FX1의 shared-law witness, FX2의 net-covariance risk, FISH의 observable information descriptors는 유지 가능한 부품이다. 이전 raw gene의 shadowing을 제거한 compiled phenotype으로 credit를 주고, 실제 mutation bank가 바뀌었는지 확인한다. Origin94 ARENA를 다음 사이클의 development로 편입할 경우 이번 판정의 frozen evidence라는 역사적 지위를 보존하고 새 holdout을 만든다.

5. **모델 freeze → 새 CAL → 선택 freeze → 자연 full-game ARENA를 한 번 시행한다.** 입력·weight·정책 선택에서 새 ARENA를 사용하지 않는다. altered policy의 occupancy는 실제 대국으로 측정한다. 독립 표본 수는 game 수와 별도로 family 수를 보고하며, 희소 decision opportunity 수를 함께 보고한다. P2를 주장하려면 정확한 A1 비교와≥30% 절감 및 strength NI의 사전 규칙을 모두 충족해야 한다.

## 범위와 중단 조건

다음 연구에서도 이론10단계 후 코딩10단계를 수행하고, 매 단계 게시·검증된 백업 뒤 같은 사이클의 중복 bundle만 정리한다. 데이터가 적다는 이유만으로 무제한 대국을 늘리지 않는다. 먼저 사전 고정한 opportunity 수 또는 자원 상한까지 수집하고, 표본 희소성·모델 부정합·실제 알고리즘 손실을 구분해 한 번 판정한다. 성능 게이트를 통과하지 못하면 기본 정책을 유지하면서 유용한 부품과 실패 원자료를 남긴다.

## 현재 실행을 재개하지 말아야 하는 지점

Origin94의 TRAIN/CAL/ARENA는 완료되었다. arena94.py나 rapfi94.py를 같은 run 경로로 다시 실행하면 이미 존재하는 shard guard가 거부한다. 이것은 실패가 아니라 중복 실행 방지다. 기존 raw를 지우고 다시 돌리지 않는다. close94.py는 마지막 게시 후 receipt·bundle·remote HEAD·raw·model identity를 검증하고 FINAL94.json 및 STATE94.json을 기록하는 종료 도구다.
