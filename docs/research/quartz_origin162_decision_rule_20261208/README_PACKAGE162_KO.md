# Quartz PhysMath–MathHarness · Origin162 C10

**2026-12-08 (KST) 추출본.** Origin162 회차가 끝난 뒤의 게시 연구 상태와 설치된 PhysMath 기본 스킬을 한
파일로 옮기려고 만든 패키지다. 이 회차에서 다룬 것은 다음과 같다.

* 온도 0 최종 수 선택 규칙
* lazy transposition-table bucket
* 규칙별 학생 재측정
* flat-prior 신경망 진단
* V3 gate
* 연구선별 수렴 판정

Origin161 패키지의 구성 위에 Origin162 연구 디렉터리를 더했다. 새 스킬 버전도, 원 저장소 변경도 아니다.

## 권위와 사용 순서

1. `QUARTZ_OVERLAY.md`: Quartz 전용 운영 계약이다. 끝에 Origin163 재개 절을 덧붙였다.
2. `physmath/SKILL.md`, `physmath/references/`: 설치된 원본 PhysMath 연구 루프다(변경 없음).
3. `.agents/skills/`, `.agents/skills.json`, `AGENTS.md`: 게시된 Quartz 프로젝트 계약이다(변경 없음).
4. `docs/research/quartz_origin162_decision_rule_20261208/`: Origin162 연구 디렉터리의 Git 추적 파일 전부다
   (원본 bytes). 주요 파일은 다음과 같다.
   * 가중치 권위: `MATHHARNESS162.json`(C10 최종)
   * 동반 정본: `MUTATIONS162.json`, `EVENTS162.json`, `HARNESS_SUMMARY162.json`, `WEIGHT_TRANSITIONS162.json`
   * 단계별 판정(novelty, significance, deploy level, convergence): `JUDGMENTS162.jsonl`과 각 후보의
     `judgment` 필드. 점수에는 들어가지 않는다.
   * 결과 보고서 `REPORT162_KO.md`, 다음 회차 계약 `NEXT163.md`
   * 기계 판독 근거 `EVIDENCE162.json`. 배포 판정은 그 안의 `results.deploy`와 `C08.md`, `C09.md`에 있다.
   * 예측 감사 `PREDICTIONS162.json`, 수렴 판정 `CONVERGENCE162.json`, lane별 결과 `LANES162.json`
   * 최종 증명 `FINAL_ATTESTATION162.json`
5. `docs/research/quartz_origin161_distill_deploy_20261207/` 이하: 직접 부모(Origin161) 정본과 그 이전 계보다
   (Origin161 패키지와 같은 bytes).
6. `figures/`: 보고서 그림(PNG)이다. Origin162 그림은 `fig162_*.png`다. 수치 원천은 `FIGDATA162.json`, 그림을
   그린 코드는 `figures162.py`다.
7. `verify_offline.py`가 하는 검사:
   * manifest 검사
   * 역사 anchor 검사
   * drift 기록 20개 검사
   * MathHarness162 의미 재계산: 같은 입력으로 `materialize()`가 동봉된 정본과 정확히 같은 객체를 만드는지 본다.
   * 판정 metadata가 판정 기록과 같은지 확인
   * 단위 테스트(`test_harness162.py`)

## 오프라인 검사

```sh
python3 verify_offline.py
```

이 검사로 다음 작업을 대신할 수는 없다.
* raw data 전량 readback
* 새 학습·게임·timing 실험
* 원격 게시
* 백업 복원

실제 복원 검사 기록은 `FINAL_ATTESTATION162.json`의 `restore` 항목에 있다. 이 항목은 백업 드라이브에 있는
`RESTORE162.json`의 사본이다.

다음 네 파일은 C10 close 뒤 패키지를 만들 때 더했다. C10의 harness 계산 결과는 바뀌지 않았다.
* `test_harness162.py`
* `verify_offline162.py`(패키지 루트에서는 `verify_offline.py`)
* 이 문서
* `figures162.py`

## 제외한 자료

다음은 담지 않았다.
* 전체 Git 저장소
* run 디렉터리: frontier 배열, 대국 기록, timing·probe raw 등. 백업 드라이브의 SHA 주소 CAS에 보존되어 있다.
* frozen·학생 모델 파일
* C02/C08 실행 파일을 포함한 빌드 산출물
* 비공개 인증자료

## Origin162 결과 요약

* **결정 규칙.** 대상은 23 lane × 256 test root다. hybrid 규칙은 V2의 macro typed regret(0.0949, 0.0661)을
  N = 32에서 0.0162 [0.0128, 0.0197], N = 128에서 0.0089 [0.0082, 0.0097] 낮춘다. 대국에서는 이 효과가 보이지
  않는다. 규칙 단독은 부하 protocol에서 0.494, 저부하 합성에서 0.525다. go13_cn과 go13_kr에서는 비우세 쪽
  prior의 pass 선호 때문에 대국이 무너진다.
* **lazy bucket.** 값은 같다. 질의 CPU 비(V2/lazy)는 macro 1.448(N = 32), 1.156(N = 128)이다. 다만 N = 128에서
  23 lane 중 16개는 더 느리다. 동시 프로세스 16개에서 진입은 수 예산의 2.57배에서 0.05배로 줄어든다.
* **gate.**
  * 클린 빌드는 test 전용 한 줄 수정 뒤 C02 실행 파일과 비트 단위로 같다.
  * lazy D3, V3 D3, 규칙 단독 D1, prior 규칙 D1, 학생 D1 21 lane·D0 2 lane이다.
  * V3의 대국 점수 0.582는 저부하 합성에서 0.507이 된다. 그래서 기본값으로 켜는 것은 아직 권하지 않는다.
* **정정.**
  * Origin161의 "모델 읽기"는 탐색마다의 table 채우기였다.
  * C06의 V2 기준선은 보고 필드 `last`가 아니라 엔진의 수다(hybrid 효과 0.0196 → 0.0162, 판정은 그대로).
* **수렴 판정**(`CONVERGENCE162.json`): 더 집중적인 연구가 필요하다.
  * cost, budget: converged
  * students: converging
  * entry, deployment, decision rule, selection, flat-prior: exploring

  다음 회차 계약은 `NEXT163.md`이며, fan-out lane 신경망 수리(GPU)가 첫 작업이다.
