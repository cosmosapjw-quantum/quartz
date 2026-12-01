"""Verify the completed Origin102 chain, frozen evidence and final backup bytes."""
from paths102 import *
import datetime
import shutil
import subprocess

def git(*args):
    return subprocess.check_output(["git",*args],cwd=ROOT,text=True).strip()

def blob(head,name):
    return subprocess.check_output(["git","show",head+":"+str((D/name).relative_to(ROOT))],cwd=ROOT)

def digest(data):
    return hashlib.sha256(data).hexdigest()

def main():
    state = read(RUN/"STATE102.json")
    assert state["stage"] == "C10" and state["next"] is None
    head = git("rev-parse","HEAD")
    assert head == state["head"] and git("branch","--show-current") == BR
    remote = git("ls-remote","origin","refs/heads/"+BR).split()[0]
    assert remote == head
    stages = [json.loads(x) for x in (D/"STAGES102.jsonl").read_text().splitlines()]
    pubs = [json.loads(x) for x in (RUN/"PUBLICATION102.jsonl").read_text().splitlines()]
    seq = [f"R{i:02}" for i in range(1,11)] + [f"C{i:02}" for i in range(1,11)]
    assert [x["stage"] for x in stages] == [x["stage"] for x in pubs] == seq
    assert int(git("rev-list","--count",BASE+".."+head)) == 20
    evidence_count,prior = 0,BASE
    for entry,pub in zip(stages,pubs):
        h = pub["head"]
        assert git("rev-parse",h+"^{tree}") == pub["tree"] and pub["remote"] == h
        subprocess.run(["git","merge-base","--is-ancestor",prior,h],cwd=ROOT,check=True)
        recorded = [json.loads(x) for x in blob(h,"STAGES102.jsonl").decode().splitlines()]
        assert recorded[-1] == entry
        assert digest(blob(h,"MATHHARNESS102.json")) == entry["weights_sha256"]
        for name,want in entry["evidence"].items():
            assert digest(blob(h,name)) == want,(entry["stage"],name)
            evidence_count += 1
        prior = h
    fr_counts = {}
    for name in ("NN_FREEZE102.json","RAPFIFREEZE102.json","MULTIFREEZE102.json","EXTERNAL_TIMING_FREEZE102.json"):
        fr = read(D/name)
        for path,h in fr["files"].items():
            assert sha(path) == h,path
        fr_counts[name] = len(fr["files"])
    amendment = read(D/"TIMING_EXECUTION102.json")
    assert sha(D/"timing_run102.py") == amendment["corrected_source_sha256"]
    assert sha(D/"timing102.py") == amendment["original_source_sha256"]
    assert sha(D/"TIMING_PLAN102.json") == amendment["original_plan_sha256"]
    assert sha(D/"NN_FREEZE102.json") == amendment["original_nn_freeze_sha256"]
    weights = read(D/"MATHHARNESS102.json")
    assert weights["history"][-1]["stage"] == "102:C10"
    assert len(weights["bank"]) == 15 and sum(weights["bank"].values()) == 16384
    ids = [x if isinstance(x,str) else x["id"] for x in weights["origin102_updates"]]
    assert len(ids) == len(set(ids)) == 5
    for prefix in ("102:fresh_nn:","102:fresh_rapfi:","102:fresh_multi:","102:cost:"):
        assert sum(x.startswith(prefix) for x in ids) == 1
    for eid in read(D/"WEIGHT_UPDATE102.json")["new_evidence"]:
        assert sum(e.get("id")==eid for e in weights["evidence"]) == 1
    nn,rp,mu = [read(D/n) for n in ("NN_ANALYSIS102.json","RAPFIAUDIT102.json","MULTIAUDIT102.json")]
    assert nn["physical_totals"]["games"] == 936 and rp["counts"]["games"] == 144 and mu["total_games"] == 504
    assert mu["total_terminal"] == 504 and mu["total_censored"] == 0
    timing,external = read(D/"TIMING102.json"),read(D/"EXTERNAL_TIMING102.json")
    assert timing["raw_queries"] == 672 and timing["measured_queries"] == 504
    assert timing["independent_strength_observations"] == 0
    assert timing["code_sha256"] == sha(D/"timing_run102.py")
    assert external["measured_queries"] == 144 and external["total_queries_including_warmups"] == 180
    assert external["sequential_execution"] and external["zero_strength_credit"]
    assert all(v["exit_code"]==0 for v in external["lanes"].values())
    integration = read(D/"INTEGRATION102.json")
    assert len(integration["checks"]) == 2 and all(c["exit_code"]==0 for c in integration["checks"])
    last = pubs[-1]
    bundle = BACKUP/last["bundle"]
    assert sha(bundle) == last["bundle_sha256"]
    subprocess.run(["git","bundle","verify",str(bundle)],cwd=ROOT,check=True,capture_output=True)
    assert set(BACKUP.glob("*.bundle")) == {bundle}
    manifest = BACKUP/last["manifest"]
    assert sha(manifest) == last["manifest_sha256"]
    data = read(manifest)["data_sha256"]
    for rel,h in data.items():
        assert sha(BACKUP/"data"/rel) == h,rel
    assert sha(BACKUP/"STATE102.json") == sha(RUN/"STATE102.json")
    assert sha(BACKUP/"PUBLICATION102.jsonl") == sha(RUN/"PUBLICATION102.jsonl")
    assert not git("diff","--name-only","HEAD")
    unexpected = [x for x in git("status","--porcelain").splitlines() if x!="?? default.log"]
    assert not unexpected,unexpected
    receipts = ["C07_RESULTS102.json","NN_ANALYSIS102.json","RAPFIAUDIT102.json","MULTIAUDIT102.json",
                "TIMING102.json","EXTERNAL_TIMING102.json","COST_LEDGER102.json","INTEGRATION102.json",
                "WEIGHT_UPDATE102.json","REVIEW_CODE102.md","REPORT102.md","NEXT102.md","DRIFT102.md"]
    out = dict(status="verified",time_utc=datetime.datetime.now(datetime.timezone.utc).isoformat(),
        final_head=head,final_tree=git("rev-parse","HEAD^{tree}"),remote_head=remote,
        stages=20,theory_stages=10,coding_stages=10,historical_stage_evidence_hashes=evidence_count,
        frozen_file_entries=fr_counts,planned_and_observed_games=1584,nn_games=936,rapfi_games=144,
        other_games=504,terminal_games=1584,censored_games=0,
        nn_timing_queries=672,external_timing_queries=180,
        bank_tokens=15,bank_sum=16384,weight_update_ids=ids,
        latest_bundle=last,backup_data_files_verified=len(data),
        removed_prior_cycle_bundles=sum(len(x["removed_duplicate_ancestors"]) for x in pubs),
        backup_scope="Local Dropbox-path bytes and cumulative incremental Git bundle verified; no cloud-sync assertion.",
        bundle_prerequisite=BASE,protected_untracked=["default.log"],
        note="Prior base history and unique input ZIP backups retained. Whole-repo Ruff clearance not implied.",
        receipts={f:sha(D/f) for f in receipts})
    write(RUN/"FINAL_VERIFICATION102.json",out)
    shutil.copy2(RUN/"FINAL_VERIFICATION102.json",BACKUP/"FINAL_VERIFICATION102.json")
    execution = read(RUN/"EXECUTION102.json")
    for item in execution["criteria"]:
        item["status"] = "verified"
    execution.update(final_head=head,final_verification=sha(RUN/"FINAL_VERIFICATION102.json"),
        scope="Requested bounded cycle complete. Empirical limitations and historical CI failures preserved.")
    write(RUN/"EXECUTION102.json",execution)
    shutil.copy2(RUN/"EXECUTION102.json",BACKUP/"FINAL_EXECUTION102.json")
    print("FINAL102_VERIFIED",head,"stages",20,"evidence",evidence_count,
          "backup_files",len(data),"final_receipt",sha(RUN/"FINAL_VERIFICATION102.json"),flush=True)

if __name__ == "__main__":
    main()
