from checkpoint109 import *
import experiment109 as ex,paid109 as p
def md(name,text):
    f=D/name;f.write_text(text.strip()+"\n");return f
def runlog(args,name,expect=None):
    pth=RUN/name
    with pth.open("w") as out:r=subprocess.run(args,cwd=ROOT,stdout=out,stderr=subprocess.STDOUT)
    s=pth.read_text()
    if expect is None:assert r.returncode==0,s[-4000:]
    else:assert r.returncode!=0 and expect in s,s[-4000:]
    print("COMMAND",name,"exit",r.returncode,flush=True)
    return r.returncode
def start():
    plan=read(D/"PLAN109.json");jobs=plan["lanes"][ex.LANE]["jobs"]
    assert len(jobs)==12 and len({j["family"] for j in jobs})==12
    for f,h in plan["assets"].items():assert sha(f)==h
    for f,h in plan["exclusion_sources"].items():assert sha(f)==h
    f=md("C01_BASELINE.md",'''# C01
Locked same evaluator Hex7 MoHex lane, 16 or 24 visit budget according to prior108 legal-count rule; SEQ and SKIP share paid prefix, BASE B32 reference. Freeze eight dev and four prospective arena families; representative and conditional strata, both roles. Compare both fixed arms. Per-move calls and outcome NI reported separately; no P2 claim. Existing evaluator assets and exclusion source hashes verified. Binary109 opt-in only, old binary107 used for negative comparison.
''')
    commit("C01","Freeze actual game assets and distinct opening-family baseline panel",[f,D/"PLAN109.json"])
    source={"source":git("rev-parse",BASE),"native_old":sha(ex.OLD),"native_new":sha(ex.NEW),"prior_runtime":sha(P108/"runtime108_fixed.py"),"historical":read(D/"HISTORICAL109.json")["source"]}
    write(D/"CODEMAP109.json",source)
    f=md("C02_CODEMAP.md",'''# C02
src/bin/quartz_multigame_decomp.rs uses existing four_axis_snapshot and rival selection after paid prefix; paid109_stats maps exact (n,w) for both root arms; paid109_cert mirrors retained102; paid109_cell consumes only root statistics. experiment109.py reads locked original108 bridge, uses one actual native request per decision; devrole first runs SKIP to determine uncertain status before SEQ or terminal outcomes. Historical labels were already credited in previous weights, use only as training.
''')
    commit("C02","Trace actual root stats, evaluator identities and intervention code path",[f,D/"CODEMAP109.json"])
    f=md("C03_DESIGN.md",'''# C03
Separate exact deterministic completion and learned risk score. For each of 42 finite candidate configurations sample 32+ anchors using frozen proposal. Family-normalized finite atoms, explicit zero shrink pseudo-family, hurdle decomposition and full covariance via atom score. Leave each fresh family out and perform inner family validation on remaining fresh families plus historical training. Require >0 paired utility versus both fixed arms and two family improvements versus each before adaptive selection; otherwise cert-only. This is a development screen, not a confidence bound. Test feature cell, tie behavior, exact intervals and native equality.
''')
    commit("C03","Specify nested family design, finite hurdle atoms and fixed-arm discriminator",[f])
    # Old binary has no receipt: actual negative behavior, not falsely labeled pre-implementation TDD.
    runlog([sys.executable,str(D/"experiment109.py"),"smoke","old"],"RED109.log","missing paid109 receipt")
    f=md("C04_EXECUTION.md",'''# C04
Actual old-binary negative control: old interface silently ignores paid109 and fails receipt assertion, as expected (RED109.log). Native implementation was already prepared in parallel, so this is differential old-vs-new rather than a strict TDD chronology. Bounded serial dev (8 families, 2 roles, maximum 3 exposure attempts), prospective 4 families, 7 games each. No resource-heavy cross-game expansion. Separate files freeze dev and arena before respective observations.
''')
    commit("C04","Actual old-binary red differential and bounded executable DAG",[f,D/"experiment109.py",D/"fit109.py",D/"test109.py"])
    runlog([sys.executable,str(D/"experiment109.py"),"smoke","new"],"GREEN109.log")
    runlog([sys.executable,str(D/"test109.py")],"UNIT109.log")
    f=md("C05_IMPLEMENTATION.md",'''# C05
Native Rust research binary successfully compiled with release thin LTO and 16 codegen units; old default paths unchanged by opt-in field. New binary native smoke checks identical paid root, exact matching SEQ choice for mask15, no extra calls for mask0; actual external evaluator. Python tests include 20,000 machine endpoint cases, exact certificate/tie, hurdle moment and feature checks. Old-binary negative observed; new green in logs. Build warnings inherited, no full Rust regression claimed.
''')
    commit("C05","Native opt-in paid-root implementation and actual green smoke",[f,ROOT/"src/bin/quartz_multigame_decomp.rs"])
    # Freeze actual native binary, plan, code and historic labels BEFORE any new outcome.
    ex.freeze("DEVFREEZE109.json",[D/"PLAN109.json",D/"MUTATIONS109.json",D/"HISTORICAL109.json",D/"paid109.py",D/"experiment109.py",D/"fit109.py",ex.NEW,ROOT/"src/bin/quartz_multigame_decomp.rs",P108/"runtime108_fixed.py",*map(Path,plan["assets"]),*map(Path,plan["exclusion_sources"])])
    # Preflight: all features native vs Python and mask15 identity; every actual move is verified.
    receipts=[]
    with ex.Session("preflight") as s:
      for j in jobs[:3]:
       h=j["h"];a=s.move(h,j,"SEQ");b=s.move(h,j,"SKIP")
       ex.rt.paircheck(ex.LANE,a,b)
       for feat in p.FEATURES:
        for mask in (0,15):
         v=s.move(h,j,"ADAPT",dict(feature=feat,buy_mask=mask))
         if v["receipt"].get("root") is not None:assert v["receipt"]["root"]==a["receipt"]["root"]
         if mask==15:assert v["move"]==a["move"] and v["calls"]<=a["calls"]
         if mask==0:assert v["calls"]==b["calls"]
         receipts.append(dict(job=j["id"],feature=feat,mask=mask,move=v["move"],calls=v["calls"],seq=[a["move"],a["calls"]],skip=[b["move"],b["calls"]],paid=v["receipt"].get("paid109")))
    write(RUN/"PREFLIGHT109.json",receipts)
    ex.dev()
    runlog([sys.executable,str(D/"fit109.py")],"FIT109.log")
    f=md("C06_DEV.md",'''# C06
DEVFREEZE109 seals inputs before fresh outcomes. Actual native feature/certificate parity on 3 roots x 7 features x 2 masks, plus baseline requests. Fresh development acquired paired fixed-tail interventions from pre-decision uncertain or representative roots with both roles; labels audited for exact shared paid prefix, action identity, own suffix accounting. FIT109 uses nested family-out validation and updates proposal once from DEVLOCK109 evidence. See actual counts and selected/fallback runtime.
''')
    commit("C06","Run native parity and paired development; fit and evidence-weight update",[f,D/"DEVFREEZE109.json",D/"DEVLOCK109.json",D/"FIT109.json",D/"MODEL109.json"])
if __name__=="__main__":start()
