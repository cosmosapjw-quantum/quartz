# Origin156: M teacher 학생 모델의 선택적 fresh-search 배포

이 묶음은 사전 지정된 23개 lane × 두 seed의 **M 학생 모델 46개 전부**를 보존한다. 학습 checkpoint는 모두 고정된 48번째 update이며, 승자 모델·유리한 seed를 고르지 않았다. 온라인 실행 arm은 항상 `cpu_fresh156`이고 immutable model binding을 사용한다. 탐색 memory reuse는 offline M teacher가 표적을 만드는 단계에서 사용됐으며, 이 launcher는 gate를 읽거나 온라인 M arm을 실행하지 않는다. 기존 기본값과 연구 하네스의 credit은 변경하지 않는다.

## 관측 근거와 범위

고정된 pilot의 M-teacher student/F-search 대 F-teacher student/F-search 비교에서, 선언된 equal-lane/equal-family unknown-outcome 구간은 `[0.002083333333333335, 0.2520833333333333]`였다. Pooled 기록은 36승/1무/37패/18미확정(92경기)이며 pooled 구간은 `[-0.20652173913043478, 0.18478260869565216]`다. Equal-family 결론과 pooled 결론을 서로 바꿔 해석하지 않는다.

동일 pilot에서 온라인 M/F 탐색 비교의 equal-family 구간은 `[-0.375, -0.125]`였고, pooled 기록은 14승/0무/21패/11미확정(46경기)였다. 이 배포 후보는 관측 후 M의 offline teacher 역할을 보존하기 위해 선택했다. 별도 독립 검증, 일반적 strength 향상이나 기본값 승격을 뜻하지 않는다. 위 구간은 미확정 결과의 결정론적 completion bounds이며 표본 confidence interval이 아니다.

별도 외부 엔진 campaign은 0승/0무/76패/0미확정(76건)이었다. 이 진단은 frozen evaluator를 사용한 기존 campaign으로, **이 M-student bundle의 외부 엔진 시험 결과가 아니다**. 새 배포 묶음이 그 격차를 해결했다는 근거는 없다.

## 실행

이 launcher는 동일하게 검증된 Origin156 checkout, venv, `research156.Native`, native binary와 **완전한 verified RUN**을 사용한다. 실행 전 provenance 확인은 원본 teacher/fit, 초기 모델, gradient archive, acceptance ledger, inference log 및 frozen panel/gate/model 자료에 의존한다. Export 뒤 원본 RUN을 제거하면 이 검증된 launcher의 실행 조건이 충족되지 않는다. 모델 파일만으로 실행되는 범용 standalone 엔진이 아니다. Manifest는 binary, 소스, 규칙 snapshot, 전체 RESULTS, 원래 fit 및 inference 기록과 모델 byte SHA를 묶는다.

```bash
QUARTZ156_PY=/home/cosmosapjw/quantum/research/quartz_origin156_amortized_memory_20261205/venv/bin/python
QUARTZ156_DOCS=/home/cosmosapjw/quantum/research/quartz_origin156_amortized_memory_20261205/docs/research/quartz_origin156_amortized_memory_20261205
"$QUARTZ156_PY" -B "$QUARTZ156_DOCS/deployment156/launch.py"
"$QUARTZ156_PY" -B "$QUARTZ156_DOCS/deployment156/launch.py" --probe-one tictactoe 1565101
"$QUARTZ156_PY" -B "$QUARTZ156_DOCS/deployment156/launch.py" --probe
```

위 변수에는 이 export를 생성한 실제 checkout 경로가 들어 있다. 첫 실행은 동일한 export를 확인한다. `--probe-one`은 지정된 lane/seed 하나, `--probe`는 46개 모두에 대해 calibration root의 fixed-logical 4-iteration 동작을 확인한다. Probe는 `cpu_fresh156`, model-only binding, no gate, 실제 Python/native inference 일치를 검사한다. 새 fit·승부·strength evidence를 만들지 않는다. 실행 로그와 영수증은 `RUN/deployment156/probes/<attempt>/`에 따로 보존하며 실패 기록을 덮어쓰지 않는다.

Python에서 `probe_one(lane, seed)`를 호출할 수도 있다. 각 모델은 `models/<lane>/<seed>/M.bin`, 원래 fit byte copy는 `provenance/<lane>/<seed>/M.fit.json`에 있다. `MANIFEST156.json`이 모든 경로와 SHA, 원래 inference 증거를 열거한다.

전체 모델 payload: **4,881,720 bytes**, 5,000,000-byte 상한 이내. 두 seed는 `[1565101, 1565103]`로 고정됐다. RESULTS SHA256: `e3dddb971e1b8453d10481d0a0e8e46a5b41965e7bbbdc79ea82b7f825b04e86`. 생성 또는 implementation probe 성공은 새로운 성능 개선 증거가 아니다.
