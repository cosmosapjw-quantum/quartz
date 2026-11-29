from plan75 import P,D,T,read,sha
import sys,time
sys.path.insert(0,str(P));from eval74 import Resident as OldResident,load_eval,from_history,won,FULL,select,allocation,apply69
class Resident(OldResident):
    def resident(self,h,choose):
        t=time.perf_counter_ns();c=time.process_time_ns();clk=time.clock_gettime_ns(self.clock);e0=self.ev.rows
        self.send(dict(cmd='research_gomoku7_origin75',history=h,cap=6,quartz=True,cache=True,allocation=3))
        calls=0;prefix=None;choice=None
        while True:
            r=self.read()
            if r.get('type')=='k47_eval':
                calls+=1;assert r['id']==calls and r['p'] in (1,-1)
                assert r['legal']==[i for i in range(49) if not (r['a']|r['b'])>>i&1]
                p,v=self.ev(r['a'],r['b'],r['p'],r['legal'])
                self.send(dict(cmd='k47_eval_reply',id=r['id'],a=r['a'],b=r['b'],p=r['p'],prior=p.tolist(),value=v))
            elif r.get('type')=='origin75_prefix':
                assert prefix is None and r['history']==h and calls==r['physical']==self.ev.rows-e0
                prefix=r;choice=choose(r);op=choice['op'];assert op==0 or r['pair_ok'] and 1<=op<=9
                ec=time.process_time_ns()+time.clock_gettime_ns(self.clock);ew=time.perf_counter_ns()
                self.send(dict(cmd='origin75_choice',op=op))
            else:break
        assert 'error' not in r,r
        assert calls==self.ev.rows-e0==r['physical_nn']==r['cache_receipt']['physical']
        r['actual_nn']=calls;r['physical_nn']=r['nn']
        if prefix is not None:
            assert r['resident75']['prefix']==prefix and r['resident75']['op']==choice['op']
            assert calls-prefix['physical']<=(0 if choice['op']==0 or choice['op']>=7 else 1 if choice['op']<=3 else 2)
            r['extra_cpu_ns']=time.process_time_ns()+time.clock_gettime_ns(self.clock)-ec;r['extra_wall_ns']=time.perf_counter_ns()-ew
        else:assert 'resident75' not in r and calls==0
        r['cpu_ns']=time.process_time_ns()-c+time.clock_gettime_ns(self.clock)-clk
        r['wall_ns']=time.perf_counter_ns()-t
        return r,choice
