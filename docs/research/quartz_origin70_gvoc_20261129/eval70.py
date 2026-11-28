from plan70 import D,T,P,P58,read,sha,SEEDS,EXTRA,NOVEL,TRANSFER
import sys,time
sys.path.insert(0,str(P))
from eval69 import n,load_eval as old_load_eval,from_history,won,FULL,select,allocation,operation
from evidence69 import apply as apply69
n.T=T
def load_eval(seed):
    q=read(D/'PLAN.json')['models'][str(seed)];assert sha(q['path'])==q['sha256']
    return old_load_eval(seed)
class Resident(n.NNServer):
    def resident(self,h,choose):
        t=time.perf_counter_ns();c=time.process_time_ns();clk=time.clock_gettime_ns(self.clock);e0=self.ev.rows
        self.send(dict(cmd='research_gomoku7_origin70',history=h,cap=5,quartz=True,cache=True,allocation=3))
        calls=0;prefix=None;choice=None
        while True:
            r=self.read()
            if r.get('type')=='k47_eval':
                calls+=1;assert r['id']==calls and r['p'] in (1,-1)
                assert r['legal']==[i for i in range(49) if not (r['a']|r['b'])>>i&1]
                p,v=self.ev(r['a'],r['b'],r['p'],r['legal'])
                self.send(dict(cmd='k47_eval_reply',id=r['id'],a=r['a'],b=r['b'],p=r['p'],prior=p.tolist(),value=v))
            elif r.get('type')=='origin70_prefix':
                assert prefix is None and r['history']==h and calls==r['physical']==self.ev.rows-e0
                prefix=r;choice=choose(r);op=choice['op'];assert op==0 or op in dict(r['targets'])
                self.send(dict(cmd='origin70_choice',op=op))
            else:break
        assert 'error' not in r,r
        assert calls==self.ev.rows-e0==r['physical_nn']==r['cache_receipt']['physical']
        r['actual_nn']=calls;r['physical_nn']=r['nn']
        if prefix is not None:
            assert r['resident70']==dict(prefix=prefix,op=choice['op'])
            assert calls-prefix['physical']<=int(choice['op']!=0)
        else:assert 'resident70' not in r and calls==0
        r['cpu_ns']=time.process_time_ns()-c+time.clock_gettime_ns(self.clock)-clk
        r['wall_ns']=time.perf_counter_ns()-t
        return r,choice
