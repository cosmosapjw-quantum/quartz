# Quartz PhysMath–MathHarness · Origin164 C10

**2026-12-08 (KST) 추출본.** Origin164 회차 마감 시점의 게시 연구 상태와 설치된 PhysMath 기본 스킬을 한 파일로 이식하기 위한 오프라인 검증 패키지다. 모든 실험·GPU 학습(192모델, `562.70 GPU-s`)·장기 서버 감사·저부하 7,392국 대국·8개 외부 엔진 분리 프로브/대국·그림 5종 렌더링·패키지 조립은 로컬 워크스테이션 `cosmosapjw`(AMD Ryzen 9 5900X 12C/24T, NVIDIA GeForce RTX 3070 8 GB, Linux)에서 실행했다.

## 핵심 성과 요약

* **`reuse164` (`D3` 최종)**: 홈오스타틱 스레드당 `32 MiB` 교차-`TypeId` 풀(`TtPool164`) + 3-상태 `QUARTZ163_TT_REUSE=0` 롤백. `2.428x(N=32)` / `1.766x(N=128)`(`LARGE12 N=128 = 1.110x`, 전 23레인 `>= 1.034x`), `G4` 초과 `0/8,832`, 4,600회 6-`TypeId` 장기 감사 `max_pool = 31.968 MiB`, `RSS drift = +1.02 MiB`, 롤백 잔류 `0 B`. `C08` 클린 `git archive HEAD` 빌드 비트 일치(`863/863` 테스트 통과).
* **`V2eb_rep16` (`D3` 최종)**: 레인별 파라미터 0개의 보편 경험 베이즈 선조체 규칙 `eb` (`kappa0 = 1.0, c_prior = 0.02`)가 `N=32` 매크로 후회 `-0.00648`과 23레인 저부하 대국 `0.5050`(**실패 `0/23`**)으로 `G1/G2/G3/G6/G7` 전원 통과(동일 조건 `V2hybrid_rep16`은 `hex5 = 0.396` 1건 실패로 `D1`).
* **대칭 마스킹 GPU 수리 & CLS 소규모 신경망 훈련 영향**: 오목/렌주 흑번 금수 $\mathbb{Z}_2$ 마스킹 수리로 `REPAIR8_164` 포화(`1.000 -> 0.060`) 및 팬아웃(`<= 0.141`) 치유, `gomoku15_omok` `0.354 -> 0.656`, `gomoku7` `0.917`. 144모델 CLS 소형 신경망(`w8`/`w16`)이 패리티 편향 `13.7x–18.4x` 감소 및 대국 **`0.671`/`0.592`** 승(`P5a` 성립).
* **8개 이종 외부 엔진 분리 검증 (`diagnostic_only = true`, `P6a` 성립)**: `Stockfish`, `Pons`, `GNU Go`, `MoHex`, `Rapfi search`, `Rapfi NNUE`, `NN7_X1.pt`, `OpenSpiel` 전 6패밀리 실행. 외부 매치 `0.231 -> 0.302` (`gomoku7` 대 `NN7_X1` **`1-11 -> 7-5`**, `MoHex` `6-2 -> 7-1`).
* **정직한 반증 및 수렴 판정**: `V4/V5_rep16`은 23레인 매크로 `0.5983`(`21/23` 통과)이나 중국룰 바둑 `go9_cn(0.366)`·`go13_cn(0.375)` 2개 레인 패스 2배 현상으로 `D1(G6)`. `CONVERGENCE164.json`은 `more focused work needed`(탐색 축 3개 -> 2개: `flat_prior`, `deployment`), `P2` 별도·미승격.

## 오프라인 검증 실행

```sh
python3 -B verify_offline.py
```

`SHA256SUMS` 전수 검증, 3개 역사 anchor blob 및 20개 drift 기록 검증, `MathHarness164`(`20` 후보 / `1,231` 문맥 / `25` 이벤트) 비트 동일 의미 재계산, `JUDGMENTS164.jsonl` 일치 확인, `test_harness164.py` 22개 단위 테스트를 오프라인으로 검증한다.
