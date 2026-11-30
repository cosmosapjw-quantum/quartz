"""Origin100 C06: same-history NN readout/call parity; no continuations or tuning."""
from pathlib import Path
from collections import Counter
import gzip,hashlib,json,os,sys,time
os.environ.update(OMP_NUM_THREADS='1',OPENBLAS_NUM_THREADS='1',MKL_NUM_THREADS='1',QUARTZ_NO_COMPILE='1')
import paths100 as p100
import neural100 as n100
import live95 as old

D,RUN=p100.D,p100.RUN
def sha(p):return hashlib.sha256(Path(p).read_bytes()).hexdigest()
def read(p):return json.loads(Path(p).read_text())
def normalized(z):
    return {k:z.get(k) for k in ('history','actual_nn','cap','visits','cache_receipt','kind')}
def main():
    plan=read(D/'PLAN100.json');models=read(D/'NN_MODELS100.json');fit=read(D/'NN_FIT100.json')
    assert sha(D/'NN_MODELS100.json')==fit['models_sha'] and sha(D/'neural100.py')==fit['module_sha']
    assert sha(old.NATIVE)==plan['nn_reference_binary']
    for v in plan['models'].values():assert sha(v['path'])==v['sha256']
    assert len(plan['nn'])==12
    raw=RUN/'NEURAL_CHECK100.jsonl.gz';summary=RUN/'NEURAL_CHECK100.json';assert not raw.exists() and not summary.exists()
    stats=Counter();changes=Counter();times=Counter();started=time.time()
    with gzip.open(raw,'wt',compresslevel=5) as f:
        for seed in sorted(map(int,plan['models'])):
            ev=old.load_eval(seed);ctx=old.nn_setup();e0=ev.rows
            with old.SequentialResident(ev,bin=old.NATIVE) as server:
                for job in plan['nn']:
                    h=job['opening'];assert old.outcome(h) is None
                    compact=old.incumbent_search(server,h,'COMPACT_GEOM',seed,ctx)
                    baseline,base_decisions=server.early(h,lambda s:old.base_decision(s,seed,ctx))
                    assert compact['played']==baseline['move']
                    for k in ('actual_nn','cap','visits','cache_receipt','kind'):
                        assert compact.get(k)==baseline.get(k),(seed,job['id'],k)
                    trace=baseline.get('prefix87',{}).get('trace',[])
                    record=dict(job=job,seed=seed,reference=baseline,reference_decisions=base_decisions,native_compact=compact,candidates={})
                    for arm in ('PAID_PRIOR','PC_ADD','PC_JOINT'):
                        ctl=n100.Controller(models[arm],seed,ctx,old.base_decision)
                        t=time.perf_counter_ns();c=time.process_time_ns();clk=time.clock_gettime_ns(server.clock)
                        result,decisions=server.early(h,ctl)
                        cpu=time.process_time_ns()-c+time.clock_gettime_ns(server.clock)-clk;wall=time.perf_counter_ns()-t
                        assert normalized(result)==normalized(baseline),(seed,job['id'],arm,'calls/cap/cache mismatch')
                        actual_trace=result.get('prefix87',{}).get('trace',[])
                        assert actual_trace==trace,(seed,job['id'],arm,'paid snapshot mismatch')
                        assert [d['go'] for d in decisions]==[d['go'] for d in base_decisions]
                        if trace:
                            assert result['move'] in trace[-1]['safe'] and result['move']==ctl.trace[-1]['move']
                            assert all(z['extra_calls']==0 for z in ctl.trace)
                            stats['active_candidate_queries']+=1
                        else:
                            assert not ctl.trace and result['move']==baseline['move'] and result['actual_nn']==0
                            stats['proof_bypass_candidate_queries']+=1
                        changes[arm]+=result['move']!=baseline['move'];times[arm]+=cpu
                        record['candidates'][arm]=dict(receipt=result,decisions=decisions,controller=ctl.trace,cpu_ns=cpu,wall_ns=wall)
                        stats['physical_calls']+=result['actual_nn'];stats['queries']+=1
                    for z in (baseline,compact):stats['queries']+=1;stats['physical_calls']+=z['actual_nn']
                    stats['same_history_contexts']+=1;stats['callback_stages_reference']+=len(trace)
                    f.write(json.dumps(record,separators=(',',':'),allow_nan=False)+'\n');f.flush()
                assert ev.rows-e0==server.checked
            print('NEURAL_CHECK_SEED',seed,'contexts',stats['same_history_contexts'],'queries',stats['queries'],'calls',stats['physical_calls'],flush=True)
    assert stats['same_history_contexts']==36 and stats['queries']==180
    out=dict(scope='Implementation integration on 12 registered fresh roots x 3 identical checkpoint evaluators. Zero continuation, zero games, zero new strength credit; no model update.',status='implementation-verified',counts=dict(stats),changes=dict(changes),candidate_cpu_ns=dict(times),seconds=time.time()-started,plan_sha=sha(D/'PLAN100.json'),model_sha=sha(D/'NN_MODELS100.json'),module_sha=sha(D/'neural100.py'),verification_source_sha=sha(Path(__file__)),binary=str(old.NATIVE),binary_sha=sha(old.NATIVE),raw_sha=sha(raw),checks=['native compact vs full callback baseline move/call/cap/cache parity','candidate exact physical calls and visit cap equal baseline at same history','paid prefix snapshots and continue decisions unchanged','all recommendations in current proof-safe mask','proof bypass preserved without controller callback'],limits=['Timing is descriptive under current host load.','No game outcome or P2/NI result.','Fresh registered histories were accessed only for implementation parity; fitted models remain frozen.'])
    text=json.dumps(out,indent=2,sort_keys=True)+'\n';summary.write_text(text);(D/'NEURAL_CHECK100.json').write_text(text)
    print(text,flush=True)
if __name__=='__main__':main()
