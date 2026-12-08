# Quartz PhysMath–MathHarness · Origin163 C10

**2026-12-08 (KST) 추출본.** Origin163 회차가 끝난 뒤의 게시 연구 상태와 설치된 PhysMath 기본 스킬을 한
파일로 옮기려고 만든 패키지다. 모든 실험·GPU 학습·DWARF 프로파일링·저부하 대국·그림 렌더링·패키지 조립은
로컬 워크스테이션 `cosmosapjw`(Ryzen 9 5900X 12C/24T, RTX 3070 8 GB)에서 실행했다. 이 회차에서 다룬 것은 다음과 같다.

* 팬아웃 8개 레인(`REPAIR8`) 진영 균형 GPU 수리 및 512-visit 타깃 재생성 (`251.34 GPU-s`)
* 저부하·레인별 한계가 들어간 개정 프로덕션 게이트(`R08 G1–G7`)
* DWARF `perf` 기반 대형 판 lazy-TT 프리페치 복구 및 스레드-로컬 `O(occupied)` 버킷 재사용(`QUARTZ163_TT_REUSE=1`)
* 수리된 신경망에서의 최종 수 규칙 및 패밀리별 `n* <= 1` `q` 대 `prior` 감사
* `B = 20,000` Holm step-down 32-시드 선택 안정성 감사(`delta = 0.010`, 학생 추가 학습 중단)

Origin158 기반 패키지에 Origin159–163 연구 디렉터리 전체를 더했다. 새 스킬 버전도, 원 저장소 변경도 아니다.

## 권위와 사용 순서

1. `QUARTZ_OVERLAY.md`: Quartz 전용 운영 계약이다. 끝에 Origin164 재개 절(`OVERLAY_APPEND163_KO.md`)을 덧붙였다.
2. `physmath/SKILL.md`, `physmath/references/`: 설치된 원본 PhysMath 연구 루프다(변경 없음).
3. `.agents/skills/`, `.agents/skills.json`, `AGENTS.md`: 게시된 Quartz 프로젝트 계약이다(변경 없음).
4. `docs/research/quartz_origin163_fanout_gate_lazy_20261208/`: Origin163 연구 디렉터리의 Git 추적 파일 전부다.
   * 가중치 권위: `MATHHARNESS163.json`(C10 최종, 20후보)
   * 동반 정본: `MUTATIONS163.json`(1,211 계승 문맥), `EVENTS163.json`, `HARNESS_SUMMARY163.json`, `WEIGHT_TRANSITIONS163.json`
   * 단계별 판정(novelty, significance, deploy level, convergence): `JUDGMENTS163.jsonl`과 각 후보의 `judgment` 필드(점수에 미반영)
   * 한국어 결과 보고서 `REPORT163_KO.md`, 다음 회차 계약 `NEXT164.md`
   * 기계 판독 근거 `EVIDENCE163.json`(배포 판정은 `results.deploy`와 `C08.md`, `C09.md`에 기록; 과학 CPU·과학 GPU·엔지니어링·백업 비용 분리)
   * 예측 감사 `PREDICTIONS163.json`(11 성립 / 4 반증 / 0 미검증), 수렴 판정 `CONVERGENCE163.json`, 레인별 결과 `LANES163.json`
   * 최종 증명 `FINAL_ATTESTATION163.json`
5. `docs/research/quartz_origin159..162_*/`: 직접 부모(Origin162) 정본과 그 이전 계보다.
6. `figures/`: 보고서 그림 5종(`fig163_1_repair.png`..`fig163_5_judgments.png`)이다. 수치 원천은 `FIGDATA163.json`, 코드는 `figures163.py`다.
7. `verify_offline.py`가 하는 검사:
   * `SHA256SUMS` 매니페스트 전량 검사
   * 3개 역사 anchor blob 검사 및 20개 drift 기록(`P2` 미승격 포함) 검사
   * `MathHarness163` 의미 재계산: `P162` 부모 정본(`MATHHARNESS162.json`, `MUTATIONS162.json`) + `EVENTS163.json`으로 `materialize()`가 동봉된 정본과 비트 동일하게 재현하는지 확인(`20` 후보 / `1,211` 문맥)
   * 판정 metadata가 `JUDGMENTS163.jsonl`과 일치하는지 확인
   * 20개 단위 테스트(`test_harness163.py`) 실행

## 오프라인 검사

```sh
python3 -B verify_offline.py
```

이 검사는 원시 데이터 전량 readback, 새 실험, 원격 게시, 백업 복원을 대체하지 않는다. 실제 백업 복원 검사 기록은 `FINAL_ATTESTATION163.json`의 `restore` 항목(백업 드라이브 `RESTORE163.json` 사본)에 있다.

## Origin163 결과 요약

* **대형 판 버킷 재사용(`reuse`, 무조건 `D3`):** `QUARTZ163_TT_REUSE=1`은 `I1–I7` 및 `35,328` 타이밍 질의에서 불일치 0건이며, `LARGE12 N=128`을 `lazy162 0.9296` -> `lazypref 0.9986` -> `reuse 1.0886`(전 23개 레인 최솟값 `go19_cn 1.0183 >= 0.95`)으로 회복하고 6패밀리 매크로 `2.740x(N=32)` / `1.924x(N=128)`, `G4` 초과 `0/8,832`(V2 27건)을 달성했다. `C08` 클린 `git archive` 빌드가 `C02` 실행 파일과 비트 일치(`860/860` 테스트 통과)해 무조건 `D3`에 도달했다.
* **`REPAIR8` GPU 수리(`251.34 GPU-s`):** 8개 레인 테스트 팬아웃이 `0.012–0.160`(`< 0.25`, `P1a` 성립), `go13` 패스 편중이 해소(`P1c` 성립)됐다. 동결 Origin159 기준선에서는 평가자 편향으로 `P1b`가 반증됐으나, 저부하 동일-CPU 실대국(`V4_rep vs V2_frozen`)에서 `REPAIR8`은 `0.7333 [0.7016, 0.7636]`(19줄 바둑 60/60 완승, 실패 0개)을 기록했다.
* **개정 저부하 `G6` 게이트(`8,160`국, 최대 기저 진입 `0.335 < 0.50`):** `V4_rep` 23개 레인 매크로는 `0.5481`이나 미수리 `gomoku15_omok`(`0.3542`, `wu95 0.454 < 0.50`)이 레인별 `G6` 하한을 위반해 `V4_repaired`는 `D1(G6)`에 머물렀다(`go9_jp 0.3780` 경계).
* **선택 안정성(`B=20,000`):** `hybrid` 기준 23/23 전 레인·32시드 `100.0%` 정확한 정규 선택(`0/736` 플립, `E4 0/1,165,824`).
* **수렴 판정(`CONVERGENCE163.json`):** `more focused work needed` (`converged`: `cost, budget, students`; `narrowing`: `entry, selection`; `exploring`: `flat_prior, decision_rule, deployment`; `outside`: `P2` 별도·미승격). 다음 회차 계약은 `NEXT164.md`다.
