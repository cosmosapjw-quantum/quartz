# 독립 네이티브 빌드와 롤백

Rust 1.100.1 (20ddd01716a87c0fcf06ae4752d85a4abc15bcdf), x86_64-unknown-linux-gnu, LLVM 23.1.5에서 빈 전용 출력 경로에 소스를 복제하고 Cargo.lock을 고정해 오프라인 release 빌드했다. GQ4 7건, 전체 실행 파일 테스트 952건이 통과했고 89건은 기존 ignore 속성에 따라 실행되지 않았다. 기존 컴파일러 경고가 남아 있다. 이전 실행 파일과 재빌드 결과를 바이트 단위 대조했다.

Rust MCTS의 SHA-256은 f8efca056bea76f8680b093f3305b964a6a916e7779a3228e01a7dd0a3cabe44다. 바이너리 자체가 출력하는 버전 1.3.0-alpha.2를 보존했다. alpha.3은 별도 종반 Rust 프로그램, CUDA 실행 경로, 런처, 가중치와 빌드 명세를 포함한 번들의 버전이다.

종반 솔버는 입력 경로가 panic 문자열에 들어간다. 동일 소스와 도구 사슬만으로 다른 디렉터리에서 처음 다시 빌드했을 때 SHA-256은 40b2bd52ddf9fc5f99066d7c7d3fc8b4d79db6a365ab1bf7eadba3d3add1ce24였다. 원 배포 바이너리와 다른 결과를 숨기지 않는다. rustc의 --remap-path-prefix로 solver.rs의 디렉터리를 최초 빌드 경로와 일치시킨 재빌드는 bd976b646ead05b7dd00d44a29fdbf183f45d0d307c788df1f6e9808a78afd7a로 바이트 일치했다. 독립 설치의 소스 확인과 행위 확인은 이 경로 조건과 별도다.

기존 alpha.2 ZIP과 설치본은 수정하지 않았다. 기존 가중치와 호스트 전송을 사용할 때에는 --model OO --reference로 실행한다. 이전 CC와 PR은 alpha.2 설치본에서만 복원한다.
