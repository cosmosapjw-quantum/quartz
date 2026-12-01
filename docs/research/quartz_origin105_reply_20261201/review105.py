"""Independent standard-library aggregate of locked receipts and OOF choices."""
from pathlib import Path
import collections, statistics as st, hashlib,json,gzip,math,subprocess
D=Path(__file__).resolve().parent;ROOT=D.parents[2];RUN=ROOT.parent/'quartz_origin105_reply_run_20261201'
def read(p):return json.loads(Path(p).read_text())
def sha(p):return hashlib.sha256(Path(p).read_bytes()).hexdigest()
def write(p,x):Path(p).write_text(json.dumps(x,indent=2,sort_keys=True,allow_nan=False)+'\n')
def main():
    lock=read(D/'LOCK105.json');am=read(D/'AMEND105.json');report=read(D/'ANALYSIS105.json')
    assert lock['freeze']==sha(D/'FREEZE105_REPAIR.json')
    for p,h in read(D/'FREEZE105_REPAIR.json')['files'].items():assert sha(p)==h
    ids={};ct=collections.Counter();cpu=[];proof=[];max_roundoff=0.;direct_checks=0
    for f in lock['files']:
        assert sha(f['file'])==f['sha256']
        for q in map(json.loads,gzip.open(f['file'],'rt')):
            j=q['job'];r=q['receipt'];z=r['anchor103'];t=q['target'];assert j['family'] not in ids
            ids[j['family']]=q;ct.update(roots=1,calls=r['actual_nn'],additional=r['actual_nn']-1,visits=r['visits'])
            assert len(z['visits'])==2 and len(z['replies105'])==2
            cpu.append(r['cpu_ns']);proof.append(sum(v['proof_ns'] for v in z['replies105']))
            a=sum(1<<x for x in j['history'][::2]);b=sum(1<<x for x in j['history'][1::2]);p=1-2*(len(j['history'])%2)
            sent={(v['a'],v['b'],v['p']):v['value'] for v in r['evaluations105']}
            for v in z['visits']+z['replies105']:
                if 'path' not in v:continue
                aa,bb,pp=a,b,p
                for m in v['path']:
                    assert (aa|bb)>>m&1==0
                    if pp==1:aa|=1<<m
                    else:bb|=1<<m
                    pp=-pp
                if not v['terminal']:
                    want=sent[aa,bb,pp]*((-1)**len(v['path']))
                    err=abs(v['root_return']-want)
                    assert err<=4*max(math.ulp(v['root_return']),math.ulp(want))
                    direct_checks+=1;max_roundoff=max(max_roundoff,err)
            for v in z['replies105']:ct[v['status']]+=1
            assert t['D']==t['Y'][1]-t['Y'][0]-.01*(t['C'][1]-t['C'][0])
    assert dict(ct)==lock['counts']==report['counts'] and len(ids)==93
    assert set(ids)=={j['family'] for j in am['roots']}
    assert ct['calls']+am['failure_physical_upper']<=480
    rows=read(RUN/'OOF105.json');idx={(r['family'],r['mode']):r for r in rows};assert len(idx)==len(rows)==279
    modes={}
    for m in ('O1','O2','JOINT'):
        rr=[idx[f,m] for f in ids]
        assert all(r['D']==ids[r['family']]['target']['D'] for r in rr)
        for r in rr:
            q=ids[r['family']];assert r['free']==int(r['mean']>0) and r['action']==int(r['post']>0)
            delta=r['D']*(r['action']-r['free'])-r['actual_charge']
            assert math.isclose(delta,r['fixed_delta'],abs_tol=1e-12)
            assert math.isclose(r['gated_delta'],delta*r['buy'],abs_tol=1e-12)
            y=q['target']['Y'];assert r['payoff_delta']==(y[1]-y[0])*(r['action']-r['free'])
        out=report['channels'][m]
        for k in ('fixed_delta','gated_delta','mse_free','mse_post','buy','changed'):
            assert math.isclose(st.mean(r[k] for r in rr),out[k],abs_tol=1e-12)
        modes[m]=dict(free_switches=sum(r['free'] for r in rr),fixed_switches_from_free=sum(r['action']!=r['free'] for r in rr),
            buys=sum(r['buy'] for r in rr),payoff_changes=sum(r['payoff_delta']!=0 for r in rr),gated_payoff_changes=sum(r['gated_payoff_delta']!=0 for r in rr),
            fixed_vs_b=st.mean(r['fixed_delta']+r['D']*r['free'] for r in rr),gated_vs_b=st.mean(r['gated_delta']+r['D']*r['free'] for r in rr))
    sm=read(RUN/'SMOKE105_RAW.json')
    assert len(sm)==9
    tests=(RUN/'REGRESSION105.log').read_text();assert '691 passed; 0 failed; 89 ignored' in tests
    # Negative request before any eval, using real binary.
    q=read(D/'RED105.json')['request'];q['anchor103']=False
    p=subprocess.Popen([str(RUN/'mcts_native105'),'--server'],stdin=subprocess.PIPE,stdout=subprocess.PIPE,stderr=subprocess.PIPE,text=True)
    p.stdin.write(json.dumps(q)+'\n');p.stdin.flush();x=json.loads(p.stdout.readline());p.terminate();p.communicate(timeout=5)
    assert 'error' in x and 'reply105 requires anchor103' in x['error'],x
    out=dict(status='verified_scoped',counts=dict(ct),direct_sign_checks=direct_checks,max_json_boundary_abs_error=max_roundoff,physical_upper_including_failed=ct['calls']+am['failure_physical_upper'],
        no_buy_smoke=9,no_buy_smoke_calls=sum(s['old']['actual_nn']+s['new']['actual_nn'] for s in sm),invalid_config=x,regression=dict(passed=691,failed=0,ignored=89,sha=sha(RUN/'REGRESSION105.log')),
        target=dict(positive_payoff=sum(q['target']['Y'][1]>q['target']['Y'][0] for q in ids.values()),negative_payoff=sum(q['target']['Y'][1]<q['target']['Y'][0] for q in ids.values()),equal_payoff=sum(q['target']['Y'][1]==q['target']['Y'][0] for q in ids.values())),
        modes=modes,cpu_ms_mean=st.mean(cpu)/1e6,reply_proof_ms_mean=st.mean(proof)/1e6,scope='Same-context independent receipt and OOF aggregation, not native subagent peer review; development labels reused, zero fresh strength credit.')
    write(D/'REVIEW105.json',out);print('REVIEW105',json.dumps(out),flush=True)
if __name__=='__main__':main()
