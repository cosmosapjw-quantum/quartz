# Quartz PhysMath–MathHarness · Origin159 C10

**2026-12-07 (KST) 추출본.** Origin159(소형 신경망과 효율적 MCTS) 회차가 끝난 뒤의 게시 연구 상태와
설치된 PhysMath 기본 스킬을 한 파일로 운반하기 위한 패키지. Origin158 패키지의 구성 위에 Origin159
연구 디렉터리를 더했다. 새 스킬 버전이나 원 저장소 변경이 아니다.

## 권위와 사용 순서

1. `QUARTZ_OVERLAY.md` : Quartz 전용 운영 계약. 끝에 Origin160 재개 절을 덧붙였다.
2. `physmath/SKILL.md`, `physmath/references/` : 설치된 원본 PhysMath 연구 루프(변경 없음).
3. `.agents/skills/`, `.agents/skills.json`, `AGENTS.md` : 게시된 Quartz 프로젝트 계약(변경 없음).
4. `docs/research/quartz_origin159_compact_search_20261207/` : Origin159 연구 디렉터리의 Git 추적
   파일 전부(원본 bytes). `MATHHARNESS159.json`이 C10 최종 가중치 권위이고 `MUTATIONS159.json`,
   `EVENTS159.json`, `HARNESS_SUMMARY159.json`, `WEIGHT_TRANSITIONS159.json`이 동반 정본이다.
   결과 보고서는 `REPORT159_KO.md`, 다음 회차 계약은 `NEXT160.md`, 기계 판독 근거는
   `EVIDENCE159.json`, 최종 증명은 `FINAL_ATTESTATION159.json`.
5. `docs/research/quartz_origin158_variance_reuse_20261206/` 이하 : 직접 부모(Origin158) 정본과
   그 이전 계보(Origin158 패키지와 동일 bytes).
6. `figures/` : 보고서 그림(PNG)과 그 수치 원천 `FIGDATA159.json`의 SHA-256.
7. `verify_offline.py` : manifest 검사, 역사 anchor 검사, MathHarness159 의미 재계산(같은 입력으로
   `materialize()`가 동봉된 네 정본과 정확히 같은 객체를 만드는지), 단위 테스트.

## 오프라인 검사

```sh
python3 verify_offline.py
```

이 검사는 raw data 전량 readback, 새 학습·게임·timing 실험, 원격 게시, 백업 복원을 대신하지 않는다.
실제 복원 검사 기록은 `FINAL_ATTESTATION159.json`의 `restore` 항목(백업 드라이브의 `RESTORE159.json`
사본)에 있다.

## 제외한 자료

전체 Git 저장소, 학습 행·평가 배열·대국 기록·timing raw 등 run 디렉터리(백업 드라이브의 SHA 주소 CAS에
보존), 1,449개 학생 모델 파일, 빌드 산출물, 비공개 인증자료는 담지 않았다.
