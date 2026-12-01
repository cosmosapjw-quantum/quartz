from checkpoint110 import *
def main():
    head=git("rev-parse","HEAD");tree=git("rev-parse","HEAD^{tree}");assert git("branch","--show-current")==BR and not git("status","--porcelain")
    assert git("ls-remote","origin","refs/heads/"+BR).split()[0]==head
    pub=[json.loads(l) for l in (BACKUP/"PUBLICATION110.jsonl").read_text().splitlines()]
    names=[f"{k}{i:02}" for k in "RC" for i in range(1,11)];assert [r["stage"] for r in pub]==names and pub[-1]["head"]==head
    bundle=BACKUP/pub[-1]["bundle"];assert sha(bundle)==pub[-1]["bundle_sha"]
    subprocess.run(["git","bundle","verify",str(bundle)],cwd=ROOT,check=True,capture_output=True)
    assert git("bundle","list-heads",str(bundle)).split()[0]==head
    count=0;objects=set()
    for r in pub:
        m=read(BACKUP/r["manifest"]);assert sha(BACKUP/r["manifest"])==r["manifest_sha"] and m["head"]==r["head"] and m["tree"]==r["tree"]
        subprocess.run(["git","merge-base","--is-ancestor",r["head"],head],cwd=ROOT,check=True)
        st=[json.loads(x) for x in subprocess.check_output(["git","show",r["head"]+":"+str((D/"STAGES110.jsonl").relative_to(ROOT))],cwd=ROOT).splitlines()]
        rec=st[-1];assert rec["stage"]==r["stage"]
        for path,h in rec["evidence"].items():
            b=subprocess.check_output(["git","show",r["head"]+":"+path],cwd=ROOT);assert hashlib.sha256(b).hexdigest()==h
        b=subprocess.check_output(["git","show",r["head"]+":"+str((D/"MATHHARNESS110.json").relative_to(ROOT))],cwd=ROOT)
        assert hashlib.sha256(b).hexdigest()==rec["weights"]
        for h in m["data"].values():assert sha(BACKUP/"objects"/h)==h;count+=1;objects.add(h)
    w=read(D/"MATHHARNESS110.json")
    assert [r["stage"] for r in w["seq110_stage_history"]]==names and sum(w["bank"].values())==16384
    assert all(not (BACKUP/r["bundle"]).exists() for r in pub[:-1])
    v=dict(head=head,tree=tree,base=BASE,branch=BR,stages=len(pub),weight_snapshots=len(w["seq110_stage_history"]),data_hash_checks=count,unique_data_objects=len(objects),retained_bundle=bundle.name,bundle_sha256=sha(bundle),removed_bundles=sum(len(r["removed"]) for r in pub),new_evidence_ids=w["seq110_proposal"]["evidence_ids"],clean=True,remote_verified=True,scope="local Dropbox filesystem only; unique historical backups untouched")
    write(BACKUP/"FINALIZE110.json",v);print(json.dumps(v,indent=2,sort_keys=True),flush=True)
if __name__=="__main__":main()
