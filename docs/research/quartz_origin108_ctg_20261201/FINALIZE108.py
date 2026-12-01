from paths108 import *
import subprocess,shutil
def git(*a):return subprocess.check_output(["git",*a],cwd=ROOT,text=True).strip()
def blob(c,f):return subprocess.check_output(["git","show",c+":"+str((D/f).relative_to(ROOT))],cwd=ROOT)
def main():
    stages=[json.loads(l) for l in (D/"STAGES108.jsonl").read_text().splitlines()]
    pubs=[json.loads(l) for l in (RUN/"PUBLICATION108.jsonl").read_text().splitlines()]
    expected=[f"{c}{i:02}" for c in "RC" for i in range(1,11)]
    assert [s["stage"] for s in stages]==[p["stage"] for p in pubs]==expected
    assert git("rev-list","--count",BASE+"..HEAD")=="20" and git("branch","--show-current")==BR
    old=BASE;hashes=0
    for s,p in zip(stages,pubs):
        h=p["head"];assert p["remote"]==h and git("rev-parse",h+"^{tree}")==p["tree"]
        subprocess.run(["git","merge-base","--is-ancestor",old,h],cwd=ROOT,check=True)
        assert hashlib.sha256(blob(h,"MATHHARNESS108.json")).hexdigest()==s["weights"]
        for f,x in s["evidence"].items():
            assert hashlib.sha256(blob(h,f)).hexdigest()==x,(s["stage"],f)
            hashes+=1
        old=h
    end=pubs[-1];assert git("rev-parse","HEAD")==end["head"]==git("ls-remote","origin","refs/heads/"+BR).split()[0]
    assert not git("status","--porcelain")
    for f,h in read(D/"ARENA_FREEZE108.json")["files"].items():assert sha(f)==h
    for f,h in read(D/"SOURCE108.json")["files"].items():assert sha(f)==h
    for lane in ("rapfi","go9","hex7_mohex"):
        z=read(D/f"DEVLOCK108_{lane}.json");assert sha(z["file"])==z["sha256"]
        for f in read(D/f"ARENALOCK108_{lane}.json")["files"]:assert sha(f["file"])==f["sha256"]
    for k,h in read(D/"SOURCE108.json")["original_blobs"].items():assert hashlib.sha256(subprocess.check_output(["git","show",k],cwd=ROOT)).hexdigest()==h
    manifest=BACKUP/end["manifest"];assert sha(manifest)==end["manifest_sha"];m=read(manifest)
    for rel,h in m["data"].items():assert sha(BACKUP/"data"/rel)==sha(RUN/rel)==h
    bundles=list(BACKUP.glob("*.bundle"));assert len(bundles)==1 and bundles[0].name==end["bundle"] and sha(bundles[0])==end["bundle_sha"]
    subprocess.run(["git","bundle","verify",str(bundles[0])],cwd=ROOT,check=True,capture_output=True)
    assert sum(len(x["removed"]) for x in pubs)==19
    assert sha(RUN/"PUBLICATION108.jsonl")==sha(BACKUP/"PUBLICATION108.jsonl")
    w=read(D/"MATHHARNESS108.json");assert len(w["origin108_updates"])==6 and all(sum(e["id"]==i for e in w["evidence"])==1 for i in w["origin108_updates"])
    assert sum(w["bank"].values())==16384
    original_head=subprocess.check_output(["git","rev-parse","HEAD"],cwd=ORIG,text=True).strip()
    assert original_head.startswith("b5ee773")
    r=dict(status="verified",stages=20,head=end["head"],tree=end["tree"],remote=end["remote"],base=BASE,stage_evidence_hashes=hashes,stage_weight_snapshots=20,freeze_files=len(read(D/"ARENA_FREEZE108.json")["files"]),backup_files=len(m["data"]),bundle=end["bundle"],bundle_sha=end["bundle_sha"],removed_duplicates=19,unique_evidence=6,development_evidence=3,fresh_external_evidence=3,original_head=original_head,scope="Local bundle/data and remote identity checked, not Dropbox cloud sync or full repo CI.")
    write(RUN/"FINALIZE108.json",r);shutil.copy2(RUN/"FINALIZE108.json",BACKUP/"FINALIZE108.json");assert sha(RUN/"FINALIZE108.json")==sha(BACKUP/"FINALIZE108.json")
    print("FINALIZE108",r,flush=True)
if __name__=="__main__":main()
