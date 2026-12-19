import json,sys,subprocess,os,math,statistics,hashlib
from pathlib import Path
root,wl,ref,cand=map(Path,sys.argv[1:])
queries=list(map(json.loads,wl.open()))
assert len(queries)==289
record={}
for mode in ["default","warm","cold"]:
    env=dict(os.environ,RAYON_NUM_THREADS="1",OMP_NUM_THREADS="1")
    if mode!="default":env["QUARTZ173_PROD"]="1"
    stream=[q for q in queries if q["cmd"]!="quit" and (mode!="warm" or q["cmd"]=="move")]
    if mode=="cold":
        stream=[dict(q,clear_tt_pool=True) if q["cmd"]=="configure_prod" else q for q in stream]
    text="".join(json.dumps(q)+"\n" for q in stream)
    (root/f"{mode}.input").write_text(text)
    values=[]; expected=None
    for trial in range(4):
        pair={}
        for name in (["ref","cand"] if trial%2==0 else ["cand","ref"]):
            path=ref if name=="ref" else cand
            prefix=root/f"{mode}.{trial}.{name}"
            cmd=["perf","stat","-x,","-e","instructions,task-clock","-o",str(prefix)+".perf",str(path),"--server"]
            proc=subprocess.run(cmd,input=text,text=True,capture_output=True,check=True,env=env,timeout=120)
            Path(str(prefix)+".responses").write_text(proc.stdout)
            selected=[]
            for q,r in zip(stream,map(json.loads,proc.stdout.splitlines()),strict=True):
                assert "error" not in r and "error_code" not in r, r
                if q["cmd"]=="configure_prod":
                    assert r["configured"] is True
                    continue
                vp=r["visit_probs"]
                assert vp and len(dict(vp))==len(vp) and all(0<=p<=1 for _,p in vp)
                assert abs(math.fsum(p for _,p in vp)-1)<=1e-6
                selected.append([r[k] for k in ("move","move_str","chosen_idx","sims_total","blocks","root_value","visit_probs")])
            assert len(selected)==144
            if expected is None:expected=selected
            assert expected==selected,mode
            pair[name]={a[2]:float(a[0]) for a in (l.split(',') for l in Path(str(prefix)+".perf").read_text().splitlines()) if len(a)>2 and a[2] in ("instructions","task-clock")}
        values.append({k:pair["cand"][k]/pair["ref"][k] for k in ("instructions","task-clock")})
    record[mode]=dict(paired_ratios=values,medians={k:statistics.median(r[k] for r in values) for k in values[0]})
    print(mode,record[mode]["medians"],flush=True)
record["binaries"]=[hashlib.sha256(p.read_bytes()).hexdigest() for p in (ref,cand)]
(root.parent/"implementation.json").write_text(json.dumps(record,indent=2))
