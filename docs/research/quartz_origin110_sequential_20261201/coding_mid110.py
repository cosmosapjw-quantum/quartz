from checkpoint110 import *
import experiment110 as ex
def runlog(args,name):
    p=RUN/name
    with p.open("w") as f:r=subprocess.run(args,cwd=ROOT,stdout=f,stderr=subprocess.STDOUT)
    assert r.returncode==0,p.read_text()[-4000:]
def main():
    assert "missing seq110 receipt" in (RUN/"RED110.log").read_text() and (RUN/"GREEN110.log").is_file()
    assert len(read(RUN/"GREEN110.log")["modes"])==8
    f=md("C05_IMPLEMENTATION.md","""# C05
Native research-only resident_pair110 implemented and release binary built. Old binary differential RED before Rust change, identical external smoke green for all eight new modes, shared paid prefix, SAFE same action and no more calls. Native step receipts include physical evaluator counts, root state, per-arm backup and decision cost. Original production search path unchanged; new opt-in request exclusive with paid109. Implementation script and exact source published.""")
    commit("C05","Implement native asymmetric micro-scheduler and observe real green",[f,D/"implement110.py",ROOT/"src/mcts/four_axis.rs",ROOT/"src/bin/quartz_multigame_decomp.rs"])
    plan=read(D/"PLAN110.json")
    files=[D/"PLAN110.json",D/"MUTATIONS110.json",D/"experiment110.py",D/"fit110.py",D/"seq_math110.py",ex.NEW,ROOT/"src/mcts/four_axis.rs",ROOT/"src/bin/quartz_multigame_decomp.rs",P109/"experiment109.py",P108/"runtime108_fixed.py",*map(Path,plan["assets"]),*map(Path,plan["exclusion_sources"])]
    ex.freeze("DEVFREEZE110.json",files)
    ex.dev()
    runlog([sys.executable,str(D/"fit110.py")],"FIT110.log")
    f=md("C06_DEV.md","""# C06
Development inputs frozen before new outcomes. Executed all ten policies per selected role on actual same-evaluator paid root, native step receipt checked against independent Python recurrence and exact certificate. Identical action tails reused, distinct actions evaluated separately with fixed continuation. Fit110 uses family nested selection and comparison to both SEQ/SKIP plus Q0; all raw data/call counts preserved. New evidence ID applied once to candidate proposal; global operator bank preserved. No claim of production strength.""")
    commit("C06","Execute real paired development, nested selection and evidence-weight update",[f,D/"DEVFREEZE110.json",D/"DEVLOCK110.json",D/"FIT110.json",D/"MODEL110.json",D/"fit110.py",D/"coding_mid110.py"])
if __name__=="__main__":main()
