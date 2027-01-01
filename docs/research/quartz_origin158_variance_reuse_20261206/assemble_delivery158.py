"""Assemble the standalone report/evidence from closed, source-bound readbacks."""

from pathlib import Path
import argparse
import hashlib
import json


def read(path):
    return json.loads(Path(path).read_text())


def ident(path):
    p = Path(path)
    return dict(
        path=str(p.resolve()),
        sha256=hashlib.sha256(p.read_bytes()).hexdigest(),
        bytes=p.stat().st_size,
    )


parser = argparse.ArgumentParser()
parser.add_argument("--base", type=Path, default=Path.cwd())
parser.add_argument("--closure", type=Path, required=True)
args = parser.parse_args()
base = args.base.resolve()
out = base / "outputs"
closure = read(args.closure)
att = closure["attestation"]
rest = closure["restoration"]
pub = closure["final_publication"]
if rest["status"] != "completed" or not closure["final_verification"]["verified"]:
    raise ValueError(
        "actual restoration and final publication verification are required"
    )
if att["stage_order"] != [f"{p}{i:02d}" for p in ("R", "C") for i in range(1, 11)]:
    raise ValueError("the ordered twenty-stage unit is incomplete")
hp = base / "work158/literature/C10_HARNESS_PROJECTION158.json"
h = read(hp)
if (
    h["candidate_count"] != 20
    or h["observed_event_count"] != 38
    or h["new_empirical_event_credit"] != 0
):
    raise ValueError("final harness scope mismatch")
head = att["scientific_head"]
final = pub["head"]
repo = "https://github.com/cosmosapjw-quantum/quartz"
doc = "docs/research/quartz_origin158_variance_reuse_20261206"
stages = att["stage_publications"]
phases = att["intermediate_phase_publications"]
removed = {
    name
    for row in stages + phases + [pub]
    for name in row["removed_duplicate_cumulative_bundles"]
}
probe = rest["probe"]
c10 = stages[-1]
preserve = f"""과학 단계의 최종 C10 commit은 `{head}`, tree는 `{att["scientific_tree"]}`다. 복구 후 attestation까지 게시한 최종 branch HEAD는 `{final}`이고 remote HEAD와 일치함을 확인했다. 원 저장소와 Origin157의 HEAD 및 tracked clean 상태도 다시 확인했다.

20개 주 단계와 10개 중간 scientific phase, 마지막 복구 attestation까지 **31개 checkpoint**를 남겼다. C10 raw snapshot은 {c10["raw_files"]:,}개 파일, {c10["raw_bytes"]:,} bytes다. 복구 기록까지 포함한 최종 snapshot은 {pub["raw_files"]:,}개 파일, {pub["raw_bytes"]:,} bytes다. 검증된 새 누적 bundle이 대체하는 중복 bundle **{len(removed)}개**를 정리했고, 단계별 manifest·고유 CAS·부모 의존 자료는 보존했다.

백업만으로 C10 소스 tree를 별도 clone에 복구했다. 이번 CAS의 **{rest["origin158_all_objects_readback"]:,}개 객체 / {rest["origin158_all_bytes_readback"]:,} bytes**를 실제 다시 읽어 SHA를 확인했다. 복원된 자료로 **head exact replay {len(probe["head_replays"])}건, 원래 48-step gradient archive {len(probe["gradient_archives"])}건, native inference {len(probe["native_inference"])}건**이 통과했다. 이 검사 범위는 새 데이터에서 학습을 다시 했다는 뜻이 아니다. 설치된 Python/NumPy/Torch/system runtime은 공유 의존성으로 명시했고, scientific source·binary·model·input·gradient는 backup에서 가져왔다.

이전 Origin157의 13GB 전체 CAS 검증은 완료된 부모 증거로 재사용했다. 이번에 실제 소비한 부모 객체는 다시 확인했지만, 부모 전량을 새로 재검증했다고 기록하지 않았다. 최종 attestation 이후에는 새로운 과학 실행을 하지 않았고, 마지막 bundle의 tree와 핵심 scientific source가 C10과 같음을 확인했다.

최종 manifest SHA-256은 `{pub["manifest_sha256"]}`다. 실제 복구 receipt, 최종 verification, 단계별 commit·manifest·삭제 목록은 함께 제공하는 Evidence JSON에 포함했다.
"""
artifact = f"""[최종 게시 연구 디렉터리]({repo}/tree/{final}/{doc})에서 단계별 문서와 코드를 읽을 수 있다. [실제 결과 요약]({repo}/blob/{final}/{doc}/RESULTS158.md), [독립 C09 검토]({repo}/blob/{final}/{doc}/C09_CLAIM_AUDIT158.md), [최종 가중치]({repo}/blob/{final}/{doc}/C10_HARNESS_PROJECTION158.md), [다음 연구 계약]({repo}/blob/{final}/{doc}/NEXT159.md)을 구분해 제공한다.

| 권위 artifact | SHA-256 |
|---|---|
| HEAD_ANALYSIS158.json | `58e5cfcedfb86a0d081f9e1857fc2cea0f8f33f375d2d056d6549ebacf68320d` |
| HEAD_REPLAY158.json | `eba12f10005dfc845b9c882ebd2e9c737168b4403b82036edfbe2fc986eb2b7c` |
| ENGINE_ANALYSIS_INPUTS158.json | `25af39d18b05231baf0066b405649e704dc784f40940c73e00883fd4cb2bdcb9` |
| MATHHARNESS158.json | `{h["source_mathharness_sha256"]}` |
| SCIENCE_COMMAND_SNAPSHOT158.json | `b12983c3bf3c09e758068adc2417762b5044a318c4aa58b56f0ff66fd64d2b8e` |
| C10 materialization verification | `51c8988ef853a694892d5648491b9601c2b58780c838120adf91dd8637aa1c6f` |

동반 `Quartz_Origin158_Evidence_20261206.json`은 실제 수치와 source identity, final publication·restore·하네스·독립 review를 합친 재현 근거다. 2.6GB급 raw 전체를 이 요약 JSON에 중복하지 않고, 보존된 manifest와 source-bound receipt로 연결한다. `Quartz_Origin158_Figure_Data.json`은 그림의 정확한 수치를 담는다.
"""
template = out / "Quartz_Origin158_Research_Report_20261206.template.md"
text = template.read_text().replace(
    "{{HARNESS_SECTION}}",
    (base / "work158/root/report_harness_fragment158.md").read_text(),
)
text = text.replace("{{PRESERVATION_SECTION}}", preserve).replace(
    "{{ARTIFACT_SECTION}}", artifact
)
if "{{" in text:
    raise ValueError("an actual-result placeholder remains")
report = out / "Quartz_Origin158_Research_Report_20261206.md"
report.write_text(text)
sources = {
    "head_and_fullnetwork_readback": base
    / "work158/theory/C09_PRELIMINARY_READBACK158.json",
    "native_and_deployment_readback": base
    / "work158/theory/C09_ROOT_GAME_READBACK158.json",
    "engine_readback": base / "work158/engines/FINAL_ENGINE_READBACK158.json",
    "harness_projection": hp,
    "C09_independent_review": base / "work158/theory/C09_CLAIM_AUDIT158.json",
    "figure_data": out / "Quartz_Origin158_Figure_Data.json",
}
evidence = dict(
    schema="origin158_standalone_evidence/v1",
    date="2026-12-06",
    date_timezone="Asia/Seoul",
    scientific_head=head,
    final_publication_head=final,
    closure=closure,
    evidence_state=dict(
        theory="derived under stated assumptions",
        numerical="finite checks",
        implementation="source-bound actual consumers",
        performance="finite selected panels; primary improvement not established",
        original_P2="unresolved and unpromoted",
        historical_individual_algorithms_rerun=0,
    ),
    source_files={k: ident(p) for k, p in sources.items()},
    readbacks={k: read(p) for k, p in sources.items()},
    report_markdown_generated_identity=ident(report),
    scope="Summary/provenance package; complete raw experiments remain in the retained source-bound remote CAS manifests",
)
dest = out / "Quartz_Origin158_Evidence_20261206.json"
dest.write_text(
    json.dumps(evidence, ensure_ascii=False, sort_keys=True, indent=2) + "\n"
)
print(
    json.dumps(
        {
            "report": ident(report),
            "evidence": ident(dest),
            "duplicate_bundles_removed": len(removed),
        },
        ensure_ascii=False,
    )
)
