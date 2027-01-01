# alpha.4 설치 및 복귀

[ZIP](https://raw.githubusercontent.com/cosmosapjw-quantum/quartz/a46c295269616612bb084dcf2823245a8b930de6/prototype/releases/quartz-engine-1.3.0-alpha.4-linux-x86_64.zip) · [체크섬](https://raw.githubusercontent.com/cosmosapjw-quantum/quartz/a46c295269616612bb084dcf2823245a8b930de6/prototype/releases/quartz-engine-1.3.0-alpha.4-linux-x86_64.zip.sha256) · [실행 안내](../../../prototype/engine4/README.md) · [실측](DELIVERY.json)

두 번 생성한 ZIP이 동일했다. 원격 파일 31,577,204바이트와 공개 체크섬을 다시 내려받아 원본과 대조했다. SHA-256은 a33e1bb32f65046ade1b2586c47f64c2bcb8675b741951dd21136d6c5231dbc5이다. 167개 본체 파일과 명세를 확인했다. CPU의 오목 예제와 alpha.3 독립 설치 복귀 모두 행동 3이었다. 명세의 새 버전은 런처·관측·교정과 모델 묶음이다. 동봉 MCTS는 이전 Rust 실행 파일과 동일해 자체 버전은 1.3.0-alpha.2다.

공유 GPU에서 9환경 4모형을 설치 경로에서 실행하고 가중치, 관측기, 합법성 및 실제 신경망 작업을 확인했다. 첫 36건의 검증 스크립트가 과거 실행 폴더에 결과를 쓰는 경로 오류가 있었다. 새 결과를 분리하고 과거 devices.json은 보존된 아카이브에서 원래 내용과 시각으로 복원했다. 과거 19개 단계 203개 파일을 전수 대조했다. 출력 경로를 수정한 후 36건을 전부 다시 실행했다. 별도로 초기 국면 TR에 가드 옵션을 적용한 9개 실측은 모두 합법 응답을 채택했고 8 ms 이내였다. 이 작은 검사는 실전 대국이나 최악 지연 보장이 아니다.

공개된 역전 대상 116개를 설치된 번들의 Python -S 스트리밍 모드에 각각 두 번 보냈다. 최초 116회와 반복 116회 모두 최적 행동을 반환했고 후자에서 새로 푼 노드는 0이었다. 원본 증명 비용은 source_nodes로 보존한다. 이 결과는 모델의 직접 예측과 구별된다.
