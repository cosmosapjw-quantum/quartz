from paths107 import *
import data106,subprocess,collections
def main():
    src=read(D/"SOURCE107.json")
    for p,h in src["files"].items():assert sha(p)==h,p
    for k,h in src["original_blobs"].items():assert hashlib.sha256(subprocess.check_output(["git","show",k],cwd=ROOT)).hexdigest()==h
    a,b=data106.load();assert len(a)==260 and len(b)==93
    p=read(P106/"NNPLAN106.json");assert len(p["dev"])==32 and len(p["arena"])==8
    w=read(D/"MATHHARNESS107.json")
    assert w["masses"]==read(P106/"MATHHARNESS106.json")["masses"] and sum(w["bank"].values())==16384
    write(D/"INTAKE107.json",dict(sources=len(src["files"]),old=len(a),matched=len(b),families=len({r["family"] for r in a}),outcomes=dict(collections.Counter(r["W"] for r in b)),bank=w["bank"],cap_formula=32*(5+9+33+65+6*49*33),scope="Historical rows are reused development only; conservative arithmetic cap corrected from typo 314784 to 314048."))
    print("INTAKE107",read(D/"INTAKE107.json"),flush=True)
if __name__=="__main__":main()
