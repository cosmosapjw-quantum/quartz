"""Preserve Origin174 suite definitions and keep per-call wire records."""
import sys,os,time,json,gzip,signal
from pathlib import Path
from c05_schedule import openings
sys.path.insert(0,str(Path.cwd()))
from tools.quartz174 import arena as a
t=Path(str(Path.cwd())+'_run')
u=Path.cwd().parent/'quartz_v110_release_20261215_run/assets'
dest=Path(os.environ['QUARTZ_TRIAL'])
a.EXT_RAW=dest
a.OLD166=dest/'fixtures'
a.OLD166.mkdir()
(a.OLD166/'exp_b_observers166').symlink_to(u/'observers')
wide=next((t/'restore169').glob('fit*.pt'))
combo=next((u/'models').glob('fit171*.pt'))
gen2=next((u/'models').glob('fit174*.pt'))
assert [a.digest(p) for p in (a.BIN,wide,combo,gen2)]==['d39ed07be322b1e9259f9124e55086f6769605db40041ced6024ea705325f42e','4baa001f2fd34368b2dd0679221b67762382f0feb244431edb97d746e5a65413','724cf08dcf13ce46f82d36a75081f225ddf9faf59beb7895fc00eb444418e1a8','a49e83e230a6ebec3e85d2c171d752e7c7a3494ef24243d0ffafdd2a1c42c7ca']
i=int(sys.argv[1])
seed=2026121650+i
def expired(*_):raise TimeoutError('reply timeout')
signal.signal(signal.SIGALRM,expired)
class Trace(a.PersistentServer174):
    index=0
    def __init__(self,*args,**kwargs):
        super().__init__(*args,**kwargs)
        self.side=Trace.index
        Trace.index+=1
    def send(self,q):
        row=dict(at=time.time_ns(),side=self.side,request=q,load=os.getloadavg())
        signal.alarm(30)
        try:
            if i in (1,2,3,4) and q['cmd']=='sample_openings':
                ans={'openings':openings(q['lane'],q['seed'],'confirmation',q['n_pairs'])}
                row.update(response=ans,source='precommitted bank')
                return ans,0
            r,dt=super().send(q)
            row.update(response=r,rtt_ns=round(dt*1e6))
            if q['cmd']=='move':assert 'error' not in r and r['budget_us']==8000 and r['clock']=='wall'
            return r,dt
        except Exception as exc:
            row['failure']=type(exc).__name__
            if isinstance(exc,TimeoutError):self.proc.kill()
            raise
        finally:
            signal.alarm(0)
            print(json.dumps(row,allow_nan=False),file=raw)
a.PersistentServer174=Trace
ids=['negative','suite1_wide169_prod_vs_fixed','suite2_combo171_prod_vs_fixed','suite3_combo171_prod_vs_alloc','suite4_gen2_174_prod_vs_fixed','suite5_rapfi_nnue_free_prod_vs_fixed','suite6_rapfi_nnue_fair_prod_vs_fixed']
try:
    with gzip.open(dest/'calls.jsonl.gz','xt',compresslevel=1) as raw:
        if i==0:
            result=a.run_weight_swap_negative_test(combo,wide)
            (dest/'negative.json').write_text(json.dumps(result))
        elif i<=4:
            a.run_gpu_suite_on_server(ids[i],[None,wide,combo,combo,gen2][i],16 if i==1 else 32,seed,'quartz_prod','plastic_ctm','budget_alloc' if i==3 else 'fixed','plastic_ctm' if i==3 else 'stat')
        else:
            suffix='_fair' if i==6 else ''
            a.run_rapfi_suite_on_server(ids[i],'gomoku15_free'+suffix,'gomoku15_freestyle'+suffix,136,seed,'quartz_prod','fixed')
finally:
    (a.OLD166/'exp_b_observers166').unlink()
    a.OLD166.rmdir()
