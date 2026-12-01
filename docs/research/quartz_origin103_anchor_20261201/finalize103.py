"""Verify stage chain, immutable evidence and latest local cumulative bundle."""
from paths103 import *
import datetime,shutil,subprocess
def git(*a):return subprocess.check_output(["git",*a],cwd=ROOT,text=True).strip()
def blob(h,n):return subprocess.check_output(["git","show",h+":"+str((D/n).relative_to(ROOT))],cwd=ROOT)
def digest(b):return hashlib.sha256(b).hexdigest()
def main():
    state=read(RUN/"STATE103.json");head=git("rev-parse","HEAD");tree=git("rev-parse","HEAD^{tree}")
    assert state["stage"]=="C10" and state["next"] is None and state["head"]==head
    remote=git("ls-remote","origin","refs/heads/"+BR).split()[0];assert remote==head
    assert git("branch","--show-current")==BR and git("rev-list","--count",BASE+".."+head)=="20"
    seq=[f"R{i:02}" for i in range(1,11)]+[f"C{i:02}" for i in range(1,11)]
    stages=[json.loads(x) for x in (D/"STAGES103.jsonl").read_text().splitlines()]
    pubs=[json.loads(x) for x in (RUN/"PUBLICATION103.jsonl").read_text().splitlines()]
    assert [x["stage"] for x in stages]==[x["stage"] for x in pubs]==seq
    evidence_count=0;prior=BASE
    for e,p in zip(stages,pubs):
        h=p["head"];assert git("rev-parse",h+"^{tree}")==p["tree"] and p["remote"]==h
        subprocess.run(["git","merge-base","--is-ancestor",prior,h],cwd=ROOT,check=True)
        assert json.loads(blob(h,"STAGES103.jsonl").decode().splitlines()[-1])==e
        assert digest(blob(h,"MATHHARNESS103.json"))==e["weights_sha256"]
        for n,want in e["evidence"].items():
            assert digest(blob(h,n))==want,(e["stage"],n)
            evidence_count+=1
        prior=h
    assert prior==head
    fr_counts={}
    for n in ("NN_FREEZE103.json","RAPFIFREEZE103.json","MULTIFREEZE103.json","EXTERNAL_TIMING_FREEZE103.json"):
        v=read(D/n)
        for f,h in v["files"].items():assert sha(f)==h,f
        fr_counts[n]=len(v["files"])
    for name in ("CAL_LOCK103.json","NN_LOCK103.json","RAPFILOCK103.json","MULTILOCK103.json"):
        lock=read(D/name)
        assert not lock.get("errors")
        for x in lock["files"]:assert sha(x["file"])==x["sha256"]
    w=read(D/"MATHHARNESS103.json");upd=read(D/"WEIGHT_UPDATE103.json")
    assert w["history"][-1]["stage"]=="103:C10"
    assert len(w["bank"])==15 and sum(w["bank"].values())==16384
    assert len(upd["ids"])==3 and len(set(upd["ids"]))==3
    assert all(sum(e.get("id")==i for e in w["evidence"])==1 for i in upd["ids"])
    assert w["masses"]==upd["new_masses"] and w["bank"]==upd["new_bank"]
    nn,rp,mu=[read(D/n) for n in ("NN_ANALYSIS103.json","RAPFIAUDIT103.json","MULTIAUDIT103.json")]
    assert nn["physical_totals"]["games"]==936 and rp["counts"]["games"]==144 and mu["total_games"]==504
    assert mu["total_terminal"]+mu["total_censored"]==504
    timing,external=read(D/"TIMING103.json"),read(D/"EXTERNAL_TIMING103.json")
    assert timing["queries"]==672 and timing["measured"]==504
    assert external["measured_queries"]==144 and external["total_queries_including_warmups"]==180
    integ=read(D/"INTEGRATION103.json");assert integ["rust_new"]["passed"]==690 and integ["rust_new"]["failed"]==0
    assert sha(RUN/"RUST_TEST103.log")==integ["rust_new"]["sha256"]
    last=pubs[-1];b=BACKUP/last["bundle"];assert sha(b)==last["bundle_sha256"]
    subprocess.run(["git","bundle","verify",str(b)],cwd=ROOT,check=True,capture_output=True)
    assert set(BACKUP.glob("*.bundle"))=={b}
    manifest=BACKUP/last["manifest"];assert sha(manifest)==last["manifest_sha256"];data=read(manifest)["data_sha256"]
    for rel,h in data.items():assert sha(BACKUP/"data"/rel)==h,rel
    assert sha(BACKUP/"STATE103.json")==sha(RUN/"STATE103.json")
    assert sha(BACKUP/"PUBLICATION103.jsonl")==sha(RUN/"PUBLICATION103.jsonl")
    assert not git("diff","--name-only","HEAD")
    unexpected=[x for x in git("status","--porcelain").splitlines() if x!="?? default.log"]
    assert not unexpected,unexpected
    receipts={n:sha(D/n) for n in ("C07_RESULTS103.json","NN_ANALYSIS103.json","RAPFIAUDIT103.json","MULTIAUDIT103.json","TIMING103.json","EXTERNAL_TIMING103.json","INTEGRATION103.json","COST_LEDGER103.json","WEIGHT_UPDATE103.json","REVIEW_RAW103.json","REVIEW_CODE103.md","REPORT103.md","NEXT103.md","DRIFT103.md","THREEWAY103.json","EVSI_BOUND103.json")}
    out=dict(status="verified",time_utc=datetime.datetime.now(datetime.timezone.utc).isoformat(),final_head=head,final_tree=tree,
      remote_head=remote,stages=20,theory_stages=10,coding_stages=10,historical_stage_evidence_hashes=evidence_count,
      frozen_file_entries=fr_counts,planned_and_observed_games=1584,nn_games=936,rapfi_games=144,other_games=504,
      terminal_games=1080+mu["total_terminal"],censored_games=mu["total_censored"],calibration_games=520,
      nn_timing_queries=672,external_timing_queries=180,bank_tokens=15,bank_sum=16384,
      weight_update_ids=upd["ids"],latest_bundle=last,backup_data_files_verified=len(data),
      removed_prior_cycle_bundles=sum(len(x["removed_duplicate_ancestors"]) for x in pubs),
      backup_scope="Local Dropbox path bytes, incremental bundle verified. No cloud sync assertion.",
      bundle_prerequisite=BASE,native_subagent_review=False,protected_untracked=["default.log"],
      receipts=receipts)
    write(RUN/"FINAL_VERIFICATION103.json",out);shutil.copy2(RUN/"FINAL_VERIFICATION103.json",BACKUP/"FINAL_VERIFICATION103.json")
    print("FINAL103_VERIFIED",head,tree,"stages",20,"evidence",evidence_count,"files",len(data),"removed",out["removed_prior_cycle_bundles"],"receipt",sha(RUN/"FINAL_VERIFICATION103.json"),flush=True)
if __name__=="__main__":main()
