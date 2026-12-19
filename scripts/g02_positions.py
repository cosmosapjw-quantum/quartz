"""Use unchanged Clean S for every decision. A disposable offline encoder provides exact GameState tensors."""
import os,sys,json,subprocess,random,hashlib
from pathlib import Path
from c03_openings import identity
sys.path.insert(0,str(Path.cwd()))
t=Path(str(Path.cwd())+'_run')
class Planes:
    def __init__(self,encoder):
        self.proc=subprocess.Popen([encoder,'--coevol166','planes'],stdin=subprocess.PIPE,stdout=subprocess.PIPE,text=True)
    def read(self,lane,indices):
        print(json.dumps([lane,indices]),file=self.proc.stdin,flush=True)
        return json.loads(self.proc.stdout.readline())
    def close(self):
        self.proc.stdin.close()
        assert self.proc.wait(timeout=10)==0
def bank(encoder,output):
    from tools.quartz174 import split as sp
    from tools.quartz174.parity import PersistentServer174
    ns={}
    exec((t/"scripts/c03_bank.py").read_text().split("s=subprocess.Popen(")[0],ns)
    assert len(ns["excluded"])==9274
    original=json.loads((t/'attempt-5/C03/raw/bank.json').read_text())
    pos=Planes(encoder)
    probe=PersistentServer174(t/'bins/clean-v12',env=dict(QUARTZ_V12_RULES_PROBE='1'))
    book={}
    sp.RUN171=t/'restore171'
    try:
        for lane,buckets in original.items():
            forbidden=ns['excluded'].union(*[set(g) for g in buckets.values()])
            reserved={sp.symmetry_orbit_key_v174(lane,r) for r in sp.load_origin171_gen0_rows(lane)}
            rng=random.Random(f'2026121700:{lane}')
            book[lane]={}
            seen=set()
            # Use distinct legal positions for each role. Repetition within training is allowed.
            for group,count in [('eval',16),('train',80)]:
                rows=[]
                new=set()
                for trial in range(10000):
                    idx=[]
                    moves=[]
                    for _ in range(5):
                        p=pos.read(lane,idx)
                        if p['finished'] or not p['legal']:break
                        k=rng.choice(p['legal'])
                        if lane=='chess':
                            r,_=probe.send(dict(cmd='move',game=lane,moves=moves,diagnostic_legal_only=True))
                            actions=dict(r['actions'])
                            assert sorted(actions)==sorted(p['legal'])
                            moves.append(actions[k][1])
                        else:moves.append(k)
                        idx.append(k)
                    if len(idx)!=5:continue
                    p=pos.read(lane,idx)
                    if p['finished'] or not p['legal']:continue
                    key=sp.symmetry_orbit_key_v174(lane,p)
                    h=identity(lane,moves)
                    if key in reserved or h in forbidden or h in seen:continue
                    if group=='eval' and key in new:continue
                    rows.append(dict(indices=idx,moves=moves,opening=h,orbit=key))
                    seen.add(h)
                    new.add(key)
                    if len(rows)==count:break
                assert len(rows)==count,(lane,group,len(rows))
                reserved.update(new)
                book[lane][group]=rows
                print(lane,group,len(rows),len(new),flush=True)
    finally:
        probe.close()
        pos.close()
    output.write_text(json.dumps(book))
if __name__=='__main__':bank(sys.argv[1],Path(sys.argv[2]))
