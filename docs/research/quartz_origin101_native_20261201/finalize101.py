"""Verify the completed twenty-stage chain and exact local backup bytes."""
from paths101 import *
import subprocess, shutil, datetime

def git(*args):
    return subprocess.check_output(["git",*args],cwd=ROOT,text=True).strip()

def blob(head, name):
    return subprocess.check_output(["git","show",head+":"+str((D/name).relative_to(ROOT))],cwd=ROOT)

def digest(data):
    return hashlib.sha256(data).hexdigest()

def main():
    state=read(RUN/"STATE101.json")
    assert state["stage"]=="C10" and state["next"] is None
    head=git("rev-parse","HEAD")
    assert head==state["head"]
    assert git("branch","--show-current")==BR
    remote=git("ls-remote","origin","refs/heads/"+BR).split()[0]
    assert remote==head
    stages=[json.loads(x) for x in (D/"STAGES101.jsonl").read_text().splitlines()]
    pubs=[json.loads(x) for x in (RUN/"PUBLICATION101.jsonl").read_text().splitlines()]
    seq=[f"R{i:02}" for i in range(1,11)]+[f"C{i:02}" for i in range(1,11)]
    assert [x["stage"] for x in stages]==[x["stage"] for x in pubs]==seq
    assert int(git("rev-list","--count",BASE+".."+head))==20
    evidence_count=0
    prior=BASE
    for entry,pub in zip(stages,pubs):
        h=pub["head"]
        assert git("rev-parse",h+"^{tree}")==pub["tree"]
        assert pub["remote"]==h
        subprocess.run(["git","merge-base","--is-ancestor",prior,h],cwd=ROOT,check=True)
        recorded=[json.loads(x) for x in blob(h,"STAGES101.jsonl").decode().splitlines()]
        assert recorded[-1]==entry
        assert digest(blob(h,"MATHHARNESS101.json"))==entry["weights_sha256"]
        for name,want in entry["evidence"].items():
            assert digest(blob(h,name))==want,(entry["stage"],name)
            evidence_count+=1
        prior=h
    assert prior==head
    fr_counts={}
    for name in ["ARENA_FREEZE101.json","MULTIFREEZE101.json"]:
        fr=read(D/name)
        for p,h in fr["files"].items():
            assert sha(p)==h,p
        fr_counts[name]=len(fr["files"])
    weights=read(D/"MATHHARNESS101.json")
    assert weights["history"][-1]["stage"]=="101:C10"
    assert len(weights["bank"])==13 and sum(weights["bank"].values())==16384
    ids=[x if isinstance(x,str) else x["id"] for x in weights["origin101_updates"]]
    assert len(ids)==len(set(ids))==3
    assert sum(x.startswith("101:fresh_main:") for x in ids)==1
    assert sum(x.startswith("101:fresh_multi:") for x in ids)==1
    a,m,t=read(D/"MAIN_ANALYSIS101.json"),read(D/"MULTIAUDIT101.json"),read(D/"TIMING101.json")
    assert a["physical_totals"]["games"]==792 and m["total_games"]==504
    assert t["queries"]==2688 and t["parity_mismatches"]==0
    last=pubs[-1]
    bundle=BACKUP/last["bundle"]
    assert sha(bundle)==last["bundle_sha256"]
    subprocess.run(["git","bundle","verify",str(bundle)],cwd=ROOT,check=True,capture_output=True)
    bundles=list(BACKUP.glob("*.bundle"))
    assert bundles==[bundle] or set(bundles)=={bundle}
    manifest=BACKUP/last["manifest"]
    assert sha(manifest)==last["manifest_sha256"]
    data=read(manifest)["data_sha256"]
    for rel,h in data.items():
        assert sha(BACKUP/"data"/rel)==h,rel
    assert sha(BACKUP/"STATE101.json")==sha(RUN/"STATE101.json")
    assert sha(BACKUP/"PUBLICATION101.jsonl")==sha(RUN/"PUBLICATION101.jsonl")
    assert not git("diff","--name-only","HEAD")
    status=git("status","--porcelain")
    unexpected=[x for x in status.splitlines() if x!="?? default.log"]
    assert not unexpected,unexpected
    out=dict(status="verified",time_utc=datetime.datetime.now(datetime.timezone.utc).isoformat(),
        final_head=head,final_tree=git("rev-parse","HEAD^{tree}"),remote_head=remote,
        stages=20,theory_stages=10,coding_stages=10,historical_stage_evidence_hashes=evidence_count,
        frozen_file_entries=fr_counts,planned_and_observed_games=1296,main_games=792,
        other_games=504,timing_queries=2688,timing_parity_mismatches=0,
        bank_tokens=13,bank_sum=16384,weight_update_ids=ids,
        latest_bundle=last,backup_data_files_verified=len(data),
        removed_prior_cycle_bundles=sum(len(x["removed_duplicate_ancestors"]) for x in pubs),
        backup_scope="Local Dropbox-path bytes and git bundle verified; no cloud-sync claim.",
        bundle_prerequisite=BASE,
        note="Origin100/base history and unique input ZIP backups retained. Source freeze and scientific checks do not imply repository-wide CI clearance.",
        receipts={f:sha(D/f) for f in ["MAIN_ANALYSIS101.json","MULTIAUDIT101.json","TIMING101.json",
             "WEIGHT_UPDATE101.json","REVIEW_CODE101.md","REPORT101.md","NEXT101.md"]})
    write(RUN/"FINAL_VERIFICATION101.json",out)
    shutil.copy2(RUN/"FINAL_VERIFICATION101.json",BACKUP/"FINAL_VERIFICATION101.json")
    execution=read(RUN/"EXECUTION101.json")
    for item in execution["criteria"]:
        item["status"]="verified"
    execution["final_head"]=head
    execution["final_verification"]=sha(RUN/"FINAL_VERIFICATION101.json")
    execution["scope"]="Requested bounded research cycle complete; empirical limits and CI issues preserved."
    write(RUN/"EXECUTION101.json",execution)
    shutil.copy2(RUN/"EXECUTION101.json",BACKUP/"FINAL_EXECUTION101.json")
    print("FINAL101_VERIFIED",head,"stages",20,"evidence",evidence_count,
          "backup_files",len(data),"final_receipt",sha(RUN/"FINAL_VERIFICATION101.json"),flush=True)

if __name__=="__main__":
    main()
