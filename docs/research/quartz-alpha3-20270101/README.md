# QUARTZ 1.3.0-alpha.3 연구 및 배포 기록

2027-01-01 KST · [설계](PROTOCOL.md) · [생산 계획](../../superpowers/plans/quartz-v1.3-production-alpha3-20270101/PLAN_KO.md) · [실행법](../../../prototype/engine3/README.md)

[Linux x86-64 ZIP](https://raw.githubusercontent.com/cosmosapjw-quantum/quartz/072dfa348864c3356fff828ee14f5ae97a6b147a/prototype/releases/quartz-engine-1.3.0-alpha.3-linux-x86_64.zip) · [체크섬](https://raw.githubusercontent.com/cosmosapjw-quantum/quartz/072dfa348864c3356fff828ee14f5ae97a6b147a/prototype/releases/quartz-engine-1.3.0-alpha.3-linux-x86_64.zip.sha256) · [재설치 검증](DELIVERY.json)

최종 ZIP의 SHA-256은 3499f84fe6074302956b128baaad69800a8f5e9616b09434f984b89d7663c841이다. 원격 파일을 다시 받아 내부 164개 파일, CPU 실행, 기존 경로 복귀 및 아홉 환경의 네 모델을 확인했다. ZIP을 별도 디렉터리에 풀고 내부 SHA256SUMS를 확인한 뒤 실행한다. 가중치는 선택 사항이다. 한 번의 호출로 GPU 예산을 보장하지 않는다.

~~~bash
sha256sum -c SHA256SUMS
python3 -B -m tools.v13.a3_runtime --game hex5 --moves '[5,12]' --model TR
python3 -B -m tools.v13.a3_runtime --game hex5 --moves '[5,12]' --model OO --reference
~~~

|노드|산출물 및 결정|
|---|---|
|A3DATA|[480판](DATA.md)과 [독립 검산](CONFIRM.md). 원 기보를 보존하고 훈련 22개와 평가 9개에서 교정된 최빈 수를 확인했다.|
|A3LEDGER|[비용과 복구](LEDGER.md). 동일 프로세스의 144개 블록 경계를 대조했다.|
|A3EXACT|[짧은 탐색의 한계](REFINE.md)와 [사목 반례](EXACT.md). 빈칸 최대 8개일 때 완전 풀이를 적용했다.|
|A3MODEL|[9회 CUDA 학습](MODEL.md), [실제 수순 복원](RESCORE.md). TR의 개선은 초기값과 계열에 민감했다.|
|A3CLOCK|[GPU 전송](GPU.md), [동일 작업과 270판](CLOCK.md), [선처리 옵션](OPTION.md), [추가 60판](LIVE.md).|
|A3BUILD|[과거 자료를 보존한 검사](BUILD.md), [네이티브 빌드](NATIVE.md). Rust MCTS는 기존 alpha.2와 바이트가 같다.|
|A3REVIEW|[결정과 민감도](REVIEW.md). 사용 가능한 개발판을 게시했다. 기한과 논리 비용에서 독립 검증 승격 조건을 충족하지 못했다.|

증명은 현재 국면의 정책 분포가 얻는 가치 하한에 적용된다. 역전 31개는 모두 전보다 좋은 최적 수로 바뀌었다. 재훈련된 TR은 같은 효과를 항상 내지 못했다. 실전 입력의 종반 후회는 세 초기값 평균 0.285156으로 CC의 0.300293보다 낮았지만 중력 사목을 빼면 차이가 0.001085로 작아졌다. 배포 시드가 평가 역전 수를 직접 맞힌 사례는 없었다. 새 교정 대상의 계열 다양화와 긴 지연 제어가 다음 과제다.
