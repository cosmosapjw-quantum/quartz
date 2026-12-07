# Quartz PhysMath–MathHarness · Origin161 C10

**2026-12-08 (KST) 추출본.** Origin161 회차(robust deadline과 allocator residency를 묶은 V2 bundle, GPU로
학습한 소형 학생 신경망의 stake 가중·앙상블 증류, 7개 기준의 production gate, 연구선별 수렴 판정)가
끝난 뒤의 게시 연구 상태와 설치된 PhysMath 기본 스킬을 한 파일로 운반하기 위한 패키지다. Origin160
패키지의 구성 위에 Origin161 연구 디렉터리를 더했다. 새 스킬 버전이나 원 저장소 변경이 아니다.

## 권위와 사용 순서

1. `QUARTZ_OVERLAY.md` : Quartz 전용 운영 계약. 끝에 Origin162 재개 절을 덧붙였다.
2. `physmath/SKILL.md`, `physmath/references/` : 설치된 원본 PhysMath 연구 루프(변경 없음).
3. `.agents/skills/`, `.agents/skills.json`, `AGENTS.md` : 게시된 Quartz 프로젝트 계약(변경 없음).
4. `docs/research/quartz_origin161_distill_deploy_20261207/` : Origin161 연구 디렉터리의 Git 추적 파일 전부
   (원본 bytes). `MATHHARNESS161.json`이 C10 최종 가중치 권위이고 `MUTATIONS161.json`, `EVENTS161.json`,
   `HARNESS_SUMMARY161.json`, `WEIGHT_TRANSITIONS161.json`이 동반 정본이다. 단계별 판정(novelty,
   significance, deploy level, convergence)은 `JUDGMENTS161.jsonl`과 각 후보의 `judgment` 필드에 있고 점수에는
   들어가지 않는다. 결과 보고서는 `REPORT161_KO.md`, 다음 회차 계약은 `NEXT162.md`, 기계 판독 근거는
   `EVIDENCE161.json`, 예측 감사는 `PREDICTIONS161.json`, 수렴 판정은 `CONVERGENCE161.json`, 배포 판정은
   `DEPLOY161.json`, 최종 증명은 `FINAL_ATTESTATION161.json`.
5. `docs/research/quartz_origin160_complete_cost_20261207/` 이하 : 직접 부모(Origin160) 정본과 그 이전
   계보(Origin160 패키지와 동일 bytes).
6. `figures/` : 보고서 그림(PNG). Origin161 그림은 `fig161_*.png`이고 수치 원천은 `FIGDATA161.json`이다.
7. `verify_offline.py` : manifest 검사, 역사 anchor 검사, MathHarness161 의미 재계산(같은 입력으로
   `materialize()`가 동봉된 정본과 정확히 같은 객체를 만드는지), 판정 metadata 검사, 단위 테스트.

## 오프라인 검사

```sh
python3 verify_offline.py
```

이 검사는 raw data 전량 readback, 새 학습·게임·timing 실험, 원격 게시, 백업 복원을 대신하지 않는다.
실제 복원 검사 기록은 `FINAL_ATTESTATION161.json`의 `restore` 항목(백업 드라이브의 `RESTORE161.json`
사본)에 있다.

## 제외한 자료

전체 Git 저장소, 학습 행·비표지 집합 U·평가 배열·대국 기록·timing raw 등 run 디렉터리(백업 드라이브의
SHA 주소 CAS에 보존), 1,518개 학생 모델 파일, 빌드 산출물, 비공개 인증자료는 담지 않았다.

## Origin161 결과 요약 (C10 close에서 덧붙임)

* V2 bundle(`QUARTZ161_V2=1`)은 동결된 production gate의 모든 기준을 통과해 D3다. 같은 결정에서 N = 128 질의
  CPU가 7.1% 적고, CPU 예산 8,832 질의 중 1.5배 초과 1건, 3배 초과 0건이다. 같은 CPU 대국에서 Origin160
  릴리스에 0.535 [0.504, 0.567]이다.
* 학생 계열: 학습 방식(LW, KS, KSW)의 네이티브 효과는 0.003 이하다. 인증 학생은 같은 CPU 대국에서 L-w32에
  0.476 [0.448, 0.502]로 마진에 못 미쳤다. 폭 64/128 학생이 폭 32보다 낫다.
* C09 진단: 온도 0의 동률은 prior가 가장 낮은 수로 결정되고, 시뮬레이션 없는 답은 가장 가능성이 낮은
  합법수다(Origin160 릴리스와 V2 공통). 그림 `fig161_4_decision_rule.png`, 근거는 `FIGDATA161.json`의
  `figure4`와 `C09.md` 4절.
* 수렴 판정(`CONVERGENCE161.json`): cost·budget·deployment converged, selection converging, students narrowing,
  decision rule exploring. 다음 회차 계약은 `NEXT162.md`.
