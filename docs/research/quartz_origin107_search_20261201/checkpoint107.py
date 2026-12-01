from paths107 import *
import subprocess,datetime,shutil
def git(*args):return subprocess.check_output(["git",*args],cwd=ROOT,text=True).strip()
def cp(stage,note,*refs):
    assert git("branch","--show-current")==BR
    p=D/"STAGES107.jsonl";hist=[json.loads(l) for l in p.read_text().splitlines()] if p.exists() else []
    assert stage==[f"{c}{i:02}" for c in "RC" for i in range(1,11)][len(hist)]
    if stage=="C05":git("add","--","src/mcts_server/k47_nn.rs","src/bin/quartz_multigame_decomp.rs")
    git("add","--",str(D.relative_to(ROOT)));git("diff","--cached","--check")
    w=read(D/"MATHHARNESS107.json");assert sum(w["bank"].values())==16384
    # New evidence is incorporated before this stage only when available. Snapshot even if unchanged.
    w["history"].append(dict(stage="107:"+stage,scope=note,evidence=refs,bank=w["bank"].copy()))
    write(D/"MATHHARNESS107.json",w)
    rec=dict(stage=stage,note=note,evidence={n:sha(D/n) for n in refs},weights=sha(D/"MATHHARNESS107.json"),time=datetime.datetime.now(datetime.timezone.utc).isoformat())
    with p.open("a") as f:f.write(json.dumps(rec,sort_keys=True)+"\n")
    pub=RUN/"PUBLICATION107.jsonl";old=[json.loads(l) for l in pub.read_text().splitlines()] if pub.exists() else []
    if old:shutil.copy2(pub,D/"PUBLICATION_PREVIOUS107.jsonl")
    git("add","--",str(D.relative_to(ROOT)));git("diff","--cached","--check");git("commit","-m",f"research(origin107 {stage}): {note[:76]}")
    head=git("rev-parse","HEAD");bundle=BACKUP/f"{stage}-{head[:12]}.bundle";git("bundle","create",str(bundle),"HEAD","^"+BASE);subprocess.run(["git","bundle","verify",str(bundle)],cwd=ROOT,check=True,capture_output=True)
    data={}
    for f in RUN.rglob("*"):
        if not f.is_file() or f.name=="PUBLICATION107.jsonl" or "__pycache__" in f.parts or f.suffix==".partial":continue
        rel=f.relative_to(RUN);dest=BACKUP/"data"/rel;dest.parent.mkdir(parents=True,exist_ok=True);h=sha(f)
        if not dest.exists() or sha(dest)!=h:shutil.copy2(f,dest)
        assert sha(dest)==h;data[str(rel)]=h
    man=BACKUP/f"MANIFEST-{stage}.json";write(man,dict(stage=stage,head=head,data=data,bundle_sha=sha(bundle)))
    git("push","origin","HEAD:refs/heads/"+BR);assert git("ls-remote","origin","refs/heads/"+BR).split()[0]==head
    removed=[]
    for z in old:
        f=BACKUP/z["bundle"]
        if f.exists():
            assert sha(f)==z["bundle_sha"];subprocess.run(["git","merge-base","--is-ancestor",z["head"],head],cwd=ROOT,check=True);f.unlink();removed.append(f.name)
    rec=dict(stage=stage,head=head,tree=git("rev-parse","HEAD^{tree}"),remote=head,bundle=bundle.name,bundle_sha=sha(bundle),manifest=man.name,manifest_sha=sha(man),files=len(data),removed=removed)
    with pub.open("a") as f:f.write(json.dumps(rec,sort_keys=True)+"\n")
    shutil.copy2(pub,BACKUP/pub.name);print("PUBLISHED107",stage,head,len(data),len(removed),flush=True)
if __name__=="__main__":cp(*sys.argv[1:])
