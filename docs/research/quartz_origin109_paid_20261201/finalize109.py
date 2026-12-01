from checkpoint109 import *
def blob(head,rel):
    return subprocess.check_output(["git","show",head+":"+rel],cwd=ROOT)
def digest(b):return hashlib.sha256(b).hexdigest()
def recover(rel,h):
    p=BACKUP/"data"/rel
    if p.is_file() and sha(p)==h:return str(p.relative_to(BACKUP))
    # This is the only rolling file identified by the complete manifest survey.
    assert rel=="R_STAGES109.log" and p.is_file(),("unrecoverable",rel,h)
    b=p.read_bytes();running=hashlib.sha256();prefix=bytearray()
    for line in [b""]+b.splitlines(keepends=True):
        prefix.extend(line);running.update(line)
        if running.hexdigest()==h:
            dest=BACKUP/"data_versions"/(h+"-R_STAGES109.log")
            dest.parent.mkdir(exist_ok=True)
            if not dest.exists():dest.write_bytes(prefix)
            assert sha(dest)==h
            return str(dest.relative_to(BACKUP))
    raise AssertionError(("prefix not recovered",rel,h))
def main():
    head=git("rev-parse","HEAD");tree=git("rev-parse","HEAD^{tree}")
    assert git("branch","--show-current")==BR and not git("status","--porcelain")
    assert git("ls-remote","origin","refs/heads/"+BR).split()[0]==head
    pub=[json.loads(l) for l in (BACKUP/"PUBLICATION109.jsonl").read_text().splitlines()]
    names=[f"{k}{i:02}" for k in "RC" for i in range(1,11)]
    assert [r["stage"] for r in pub]==names
    assert pub[-1]["head"]==head and pub[-1]["tree"]==tree
    final=BACKUP/pub[-1]["bundle"]
    assert sha(final)==pub[-1]["bundle_sha"]
    subprocess.run(["git","bundle","verify",str(final)],cwd=ROOT,check=True,capture_output=True)
    assert git("bundle","list-heads",str(final)).split()[0]==head
    index={};total=0;versions=set()
    for r in pub:
        assert r["head"]==r["remote"]
        assert sha(BACKUP/r["manifest"])==r["manifest_sha"]
        m=read(BACKUP/r["manifest"]);assert m["head"]==r["head"] and m["tree"]==r["tree"] and m["bundle_sha"]==r["bundle_sha"]
        subprocess.run(["git","merge-base","--is-ancestor",r["head"],head],cwd=ROOT,check=True)
        stages=[json.loads(l) for l in blob(r["head"],str((D/"STAGES109.jsonl").relative_to(ROOT))).splitlines()]
        t=stages[-1];assert t["stage"]==r["stage"]
        assert digest(blob(r["head"],str((D/"MATHHARNESS109.json").relative_to(ROOT))))==t["weights"]
        for rel,h in t["evidence"].items():assert digest(blob(r["head"],rel))==h,(r["stage"],rel)
        rr={}
        for rel,h in m["data"].items():
            loc=recover(rel,h);rr[rel]=dict(sha256=h,backup=loc);total+=1
            if loc.startswith("data_versions/"):versions.add(loc)
        index[r["stage"]]=rr
    write(BACKUP/"VERIFIED_DATA_INDEX109.json",index)
    # Only delete redundant bundles from this exact receipt chain, after all
    # old data versions AND every historical commit and stage hash were verified.
    removed=[];already=[]
    for r in pub[:-1]:
        f=BACKUP/r["bundle"]
        if f.exists():
            assert sha(f)==r["bundle_sha"];f.unlink();removed.append(f.name)
        else:already.append(f.name)
    assert final.is_file() and sha(final)==pub[-1]["bundle_sha"]
    assert len(removed)+len(already)==19
    w=read(D/"MATHHARNESS109.json")
    assert [x["stage"] for x in w["paid109_stage_history"]]==["109:"+n for n in names]
    assert sum(w["bank"].values())==16384
    summary=dict(head=head,tree=tree,branch=BR,base=BASE,remote_verified=True,stages=len(pub),stage_data_hashes=total,restored_log_versions=len(versions),redundant_bundles_removed=len(removed)+len(already),removed_now=removed,already_removed=already,retained_bundle=final.name,retained_bundle_sha256=sha(final),bundle_bytes=final.stat().st_size,final_data_files=pub[-1]["data_files"],weight_snapshots=len(w["paid109_stage_history"]),new_evidence_ids=w["paid109_proposal"]["evidence_ids"],worktree_clean=True,scope="Dropbox local filesystem only, not cloud sync; Origin108 and unrelated worktrees/backups untouched")
    write(BACKUP/"FINALIZE109.json",summary)
    print(json.dumps(summary,indent=2,sort_keys=True),flush=True)
if __name__=="__main__":main()
