from pathlib import Path
import os,json,sys,hashlib,subprocess,shutil,datetime
D=Path(__file__).resolve().parent;ROOT=D.parents[2];RUN=ROOT.parent/"quartz_origin109_paid_run_20261201";BACKUP=Path.home()/"Dropbox/personal_projects/quartz_origin109_paid_backups"
BASE="dee6b609a67d91893a63efcf239648d276754530";BR="research/quartz-origin109-paid-20261201";P108=ROOT.parent/"quartz_audit104_20261201/docs/research/quartz_origin108_ctg_20261201"
RUN.mkdir(exist_ok=True);BACKUP.mkdir(exist_ok=True)
def sha(p):return hashlib.sha256(Path(p).read_bytes()).hexdigest()
def read(p):return json.loads(Path(p).read_text())
def write(p,v):Path(p).write_text(json.dumps(v,indent=2,sort_keys=True,allow_nan=False)+"\n")
def git(*a):return subprocess.check_output(["git",*a],cwd=ROOT,text=True).strip()
def commit(stage,note,files):
    assert git("branch","--show-current")==BR
    st=D/"STAGES109.jsonl";prior=[json.loads(l) for l in st.read_text().splitlines()] if st.exists() else []
    assert stage==[f"{k}{i:02}" for k in "RC" for i in range(1,11)][len(prior)],(stage,len(prior))
    wp=D/"MATHHARNESS109.json"
    w=read(wp);assert sum(w["bank"].values())==16384
    record=dict(stage="109:"+stage,note=note,prior_weights=sha(wp),proposal=w.get("paid109_proposal",{}).get("masses",{}),evidence_ids=w.get("paid109_proposal",{}).get("evidence_ids",[]),bank=w["bank"])
    w.setdefault("paid109_stage_history",[]).append(record);write(wp,w)
    evid={str(Path(p).relative_to(ROOT)):sha(p) for p in files if Path(p).is_file()}
    with st.open("a") as f:f.write(json.dumps(dict(stage=stage,note=note,evidence=evid,weights=sha(wp),utc=datetime.datetime.now(datetime.timezone.utc).isoformat()),sort_keys=True)+"\n")
    pub=BACKUP/"PUBLICATION109.jsonl";old=[json.loads(l) for l in pub.read_text().splitlines()] if pub.exists() else []
    for f in files+[wp,st]:git("add","--",str(Path(f).relative_to(ROOT)))
    git("diff","--cached","--check");git("commit","-m",f"research(origin109 {stage}): {note[:76]}")
    head=git("rev-parse","HEAD");bundle=BACKUP/f"{stage}-{head[:12]}.bundle"
    git("bundle","create",str(bundle),"HEAD","^"+BASE)
    subprocess.run(["git","bundle","verify",str(bundle)],cwd=ROOT,check=True,capture_output=True)
    data={}
    for f in RUN.rglob("*"):
        if not f.is_file() or "__pycache__" in f.parts or f.suffix==".partial":continue
        rel=f.relative_to(RUN);dest=BACKUP/"data"/rel;dest.parent.mkdir(parents=True,exist_ok=True);h=sha(f)
        if not dest.exists() or sha(dest)!=h:shutil.copy2(f,dest)
        assert sha(dest)==h;data[str(rel)]=h
    man=BACKUP/f"MANIFEST-{stage}.json";write(man,dict(stage=stage,head=head,base=BASE,tree=git("rev-parse","HEAD^{tree}"),bundle_sha=sha(bundle),data=data))
    git("push","origin","HEAD:refs/heads/"+BR)
    assert git("ls-remote","origin","refs/heads/"+BR).split()[0]==head
    removed=[]
    for z in old:
        f=BACKUP/z["bundle"]
        if f.exists():
            assert sha(f)==z["bundle_sha"]
            subprocess.run(["git","merge-base","--is-ancestor",z["head"],head],cwd=ROOT,check=True)
            # Old manifest may name a previous version of a data file; retain its bytes if changed.
            oldman=read(BACKUP/z["manifest"])
            if all(data.get(k)==h for k,h in oldman["data"].items()):
                f.unlink();removed.append(f.name)
    rec=dict(stage=stage,head=head,tree=git("rev-parse","HEAD^{tree}"),remote=head,bundle=bundle.name,bundle_sha=sha(bundle),manifest=man.name,manifest_sha=sha(man),data_files=len(data),removed=removed)
    with pub.open("a") as f:f.write(json.dumps(rec,sort_keys=True)+"\n")
    print("PUBLISHED109",stage,head,"files",len(data),"removed",len(removed),flush=True)
if __name__=="__main__":commit(sys.argv[1],sys.argv[2],[ROOT/p for p in sys.argv[3:]])
