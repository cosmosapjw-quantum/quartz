# QUARTZ 1.3.0-alpha.2 · Rust 통합 엔진과 CLIPR-Net

[Linux x86-64 ZIP](https://raw.githubusercontent.com/cosmosapjw-quantum/quartz/2233ac465b8a2bb92f05357ea2d720c9bca74162/prototype/releases/quartz-engine-1.3.0-alpha.2-linux-x86_64.zip) · [검사 파일](../../../prototype/releases/quartz-engine-1.3.0-alpha.2-linux-x86_64.zip.sha256) · [설치 및 연결](../../../prototype/engine/README.md) · [패키지 CI](https://github.com/cosmosapjw-quantum/quartz/actions/runs/53119663343) · [연구 DAG](../../superpowers/plans/quartz-v1.3-production-alpha2-20270101/PLAN_KO.md)

2027-01-01 KST. 표준 실행 경로와 독립된 Linux 통합판을 제공한다. 압축을 푼 디렉터리에서 실행한다. glibc 2.39 이상, 시험 환경은 Python 3.12 및 GPU의 경우 PyTorch 2.11.0+cu128과 NumPy다. CPU에서 첫 두 줄, CUDA에서 마지막 두 줄을 시험했다.

~~~bash
sha256sum -c SHA256SUMS
python3 -B -m tools.v13.alpha_runtime --game gomoku7 --moves '[0,7,1,8,2,16]' --trace
python3 -B -m tools.v13.alpha_runtime --model CC --game gomoku7 --moves '[0,17,4,3]'
printf '%s\n' '[]' '[5,12]' | python3 -B -m tools.v13.alpha_runtime --model PR --game hex5 --stream
~~~

## 구현과 측정

[계약](CONTRACT.md)과 [원 연구 명제](../../THESIS.md)를 출발점으로 사용했다. [Rust 변경](NATIVE.md)은 한 프로세스에서 상위 두 상한, 루트 재사용, 필요할 때만 정렬하는 방식으로 전술 검사를 수행한다. [실행 경로](RUNTIME.md)는 원 제어기에 관측 정보를 공급하며, 두 번째 신경망이 탐색을 지시하지 않는다. [배포 점검](DELIVERY.json)은 9환경과 3개 모델의 27가지 조합에서 실제 GPU 탐색과 합법 착수를 확인했다. 같은 소스에서 독립 빌드한 바이너리와 두 번 생성한 ZIP이 각각 바이트 일치했다.

| 비교 | 측정 단위 | 기존 → 새 합계 | 해석 |
|---|---|---:|---|
| [기보](BENCH.md) | 1,188수 양방향 | 491.43 → 82.78 ms | 175,467개 구간과 선택 보존 |
| [CPU](BENCH.md) | MCTS 640쌍 | 434.21 → 272.56 ms | CPU 4블록 상한. 일부 꼬리 악화 |
| [CUDA](GPU.md) | 워커 1,944쌍 | 2,830.94 → 2,658.43 ms | 측정한 출력 바이트 일치 |
| [배포본](WIRE.md) | GPU MCTS 480쌍 | 842.08 → 732.97 ms | 같은 OO, 29,584회씩, 12.96% 감소 |

관측한 비용은 공유 호스트에 한정된다. CPU 및 워커 비율을 곱하지 않는다. [756판](PLAY.md)은 전체 추론 경로를 쓴 8 ms 요청 예산의 별도 대국이다. 31,163수 중 25건이 늦었고 3판은 미완주다. 5환경에서 OO의 반박 켬·끔 승점률 차이는 +8.68%p였다. [첫 분기 대조](CAUSE.md)에서는 270쌍 중 15쌍만 동일 원안이 반박으로 갈렸고 그중 2쌍에서만 방문분포까지 같았다. 대국 결과를 반박 자체의 순수 효과로 간주하지 않는다.

[자기학습](LEARN.md)은 3,025행, 3개 초기화와 3개 표적, 2,295회 갱신이다. 기존 CC 대비 새 PR이 추가로 바꾼 행은 4개였다. 정확 종반의 평균 1순위 후회는 CC 0.28630, PR 0.29248이다. 실시간 대국은 개시별 편차가 크다. PR의 기력 향상은 미확립이며 OO와 CC를 함께 제공한다. [보수적 질량 이동](TRANSPORT.md)은 이 한계를 반영한 후속 CPU 실험으로 배포 가중치와 분리했다.

## 증거와 사용 범위

원격 패키지 커밋은 2233ac465b8a2bb92f05357ea2d720c9bca74162, ZIP SHA-256은 `96ce82a26406b72e1eae30f026ec0dd0b4c7549757a3c0c319e131ded2ead540`이다. 배포된 시험판을 사용하려면 위의 링크만 필요하다. 전체 원시 기보, 중단한 첫 실험과 학습 반복의 가중치는 워크스테이션의 별도 백업에 보존한다. 전역 서식 검사 실패는 기존 소스에서 분리해 추적한다. 전용 CI는 전체 엔진 승격을 허용하지 않는다.
