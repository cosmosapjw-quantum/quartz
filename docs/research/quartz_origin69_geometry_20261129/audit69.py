from plan69 import D,T,P,P58,SEEDS,EXTRA,NOVEL,TRANSFER,ARMS,DEV,sha,read,raw
from collections import Counter,defaultdict
import sys,json,gzip,math,multiprocessing as mp
from concurrent.futures import ProcessPoolExecutor
sys.path.insert(0,str(P));import audit68 as old
a=old.a
NEW=('OLD','CAP','GEOM','G68')
def coordinate_counts(h,ms):
    out={}
    for m in ms:
        g,_=old.coordinate_candidate(h,m)
        out[str(m)]=[len(g[s][k]) for s in ('own','opp') for k in ('wins','pairs','forks')]+[g['reply_count'],g['legal_count']]
    return out
def check_observation(r,z,kind,all_safe=False):
    aa,bb,x=old.base_features(r);assert (aa,bb)==(z['a'],z['b']) and aa!=bb
    fs={'OLD':x,'CAP':x+[x[i]*x[j] for i in range(1,7) for j in range(i,7)]}
    if kind in ('GEOM','G68'):
        ms=r['allocation65']['safe'] if all_safe else [aa,bb]
        q=coordinate_counts(r['history'],ms);assert z['counts']==q
        def v(m):
            n=q[str(m)];return [u/(1+u) for u in n[:6]]+[n[6]/max(1,n[7])]
        u,v0=v(aa),v(bb);fs['GEOM']=x+u+v0+[(j-i)/2 for i,j in zip(u,v0)]
    else:assert z['counts'] is None
    assert set(fs)==set(z['features'])
    for k,v in fs.items():old.close(v,z['features'][k])
    return fs,0
def check_evidence(r,kind,model):
    if 'allocation65' not in r:assert 'evidence69' not in r;return r['move'],0
    aa,bb,x=old.base_features(r);z=r['evidence69'];assert z['a']==aa and z['b']==bb and z['kind']==kind
    if aa==bb:assert z['chosen']==aa and z['observation'] is None;return aa,0
    fs,cost=check_observation(r,z['observation'],kind);u,v,g=old.predict(model[kind],fs['GEOM' if kind=='G68' else kind])
    assert abs(u-z['r'])<1e-12 and abs(g-z['gain'])<1e-12;old.close(v,z['q'])
    m=bb if z['gain']>0 else aa;assert m==z['chosen'] and (abs(g)<1e-14 or (g>0)==(z['gain']>0))
    a.CT['evidence_discord']+=1;a.CT['evidence_switch']+=m!=aa
    return m,0
def check_game(g,start,color,policy,regime=None,model=None):
    h=list(start);ct=Counter()
    for i,r in enumerate(g['rows']):
        side=1-2*(len(h)%2);q=side==color;aa,bb=a.v.orient(h,7);bd,g0=a.v.base(aa,bb,7)
        assert r['history']==h and r['move'] in bd and r['played'] in bd and r['ply']==len(h) and r['player']==side and r['arm']==('Q' if q else 'B') and r['lock']==q
        actual=regime if regime is not None and i else policy;pol='MA4' if actual in ('VOTE',*NEW) else actual
        if q:
            if pol in ('FOCUS','EXPAND'):old.old.old.check_operation(h,r,pol)
            elif pol=='MA4':old.old.old.old.check_new(h,r,'MA4')
            else:
                # Reuse older independent H4/FREE per-root logic from audit64.
                z=r['partial'];assert bool(z)==(g0 is None);cap=20
                if z:
                    bds=a.replay_proof(h,7,z)
                    if z['cert'] is not None:
                        assert r['kind']=='PARTIAL47' and r['move']==z['cert'];a.vote(h,7,r,True,cap)
                    else:
                        rr=r
                        if pol=='FREE':
                            e=r['early'];assert e['op']==8 and ('select63' in r)==e['reached']
                            if e['reached']:rr=old.old.old.old.old.check_select(h,r,bds,'FREE')
                            rr=dict(rr,early=dict(rr['early'],op=1))
                        a.inspect_early(h,rr,bds,dict(horizon=4),'STOP')
                        a.vote(h,7,rr,True,rr['cap'],rr['original_move'])
                        assert rr['move']==a.v.changed(rr['original_move'],rr['votes'],bds,7)
                else:a.vote(h,7,r,True,cap)
                a.cache_check(h,r)
        else:
            assert not r['partial'] and 'allocation65' not in r;a.vote(h,7,r,False,32);a.cache_check(h,r)
        played=r['move'];cost=0
        if q and actual in NEW:played,cost=check_evidence(r,actual,model)
        elif q and actual=='VOTE' and 'allocation65' in r:played=r['allocation65']['fallback']
        else:assert 'evidence69' not in r
        assert r['played']==played
        tag='Q' if q else 'B'
        for k,f in [('nn','actual_nn'),('logical','nn'),('cpu','cpu_ns'),('wall','wall_ns')]:
            assert type(r[f]) is int and r[f]>=0;ct[tag+k]+=r[f]+(cost if k in ('nn','logical') else 0)
        ct['probe_nn']+=cost;ct[tag+'moves']+=1;ct['moves']+=1;h.append(r['played'])
    aa,bb,w=a.v.replay(h,7);assert h==g['history'] and (w or aa|bb==a.v.G[7][1]) and w==g['winner'] and g['score2']==1+color*w
    assert g['actual_nn']==ct['Qnn']+ct['Bnn'] and g['nn']==ct['Qlogical']+ct['Blogical'] and g['targets']==g['switches']==0 and g['probe_nn']==ct['probe_nn']
    ct.update(games=1,score2=g['score2'],wins=int(g['score2']==2),draws=int(g['score2']==1),losses=int(g['score2']==0),targets=0,switches=0);return dict(ct)

def check_dev(j,z):
    assert set(z['games'])=={'FREE','MA4'};ac={};ref=None;aa=j['incumbent'];bb=j['snapshot']['fallback']
    for reg,gs in z['games'].items():
        assert set(gs)==set(DEV)
        for arm,g in gs.items():
            assert g['policy']==arm and g['regime']==reg;ac[reg,arm]=check_game(g,j['history'],j['color'],arm,reg)
            r=g['rows'][0];assert r['allocation65']==j['snapshot'] and r['partial']['bounds']==j['bounds'] and r['actual_nn']==j['root_nn'] and r['played']==(aa if arm=='MA4' else bb)
            if ref is None:ref=r
            assert old.old.sem({k:v for k,v in r.items() if k!='played'})==old.old.sem({k:v for k,v in ref.items() if k!='played'})
    fs,cost=check_observation(ref,z['observation'],'GEOM',True);a.CT['diagnostic_probe_nn']+=cost;a.CT['geometry_candidates']+=len(z['observation']['counts'])
    return ac,dict(id=j['id'],domain=j['domain'],source=j['source'],split=j['split'],family=j['family_id'],labels={k:z['games'][k]['VOTE']['score2']-z['games'][k]['MA4']['score2'] for k in ('FREE','MA4')},features=fs,probe_nn=cost)
def shard(arg):
    mode,meta=arg;a.CT.clear();a.EX.clear();f=T/meta['file'];assert sha(f)==meta['sha256'];pl=read(D/'PLAN.json');ct=Counter();rows=[];model=read(D/'MODELS.json') if mode!='DEV' else None
    def count(c):
        ct['games']+=1;ct['moves']+=c['moves'];ct['physical']+=c['Qnn']+c['Bnn'];ct['logical']+=c['Qlogical']+c['Blogical'];ct['probe_nn']+=c['probe_nn']
    for z in raw(f):
        if mode=='DEV':
            j=z['job'];assert j==pl['roots'][j['id']];ac,x=check_dev(j,z)
            for c in ac.values():count(c)
            ct['roots']+=1;ct['diagnostic_probe_nn']+=x['probe_nn'];ct['geometry_candidates']+=len(z['observation']['counts']);rows.append(x)
        else:
            g=z['H4'];j=pl['jobs'][g['job']['id']];seed=g['seed'];color=g['color'];ac={};assert j['panel']==mode
            for arm in ARMS:
                g=z[arm];assert g['job']==j and g['seed']==seed and g['color']==color and g['policy']==arm and g['regime'] is None
                c=check_game(g,j['opening'],color,arm,model=model);ac[arm]=c;count(c)
            ct['episodes']+=1
            rows.append(dict(id=j['id'],seed=seed,color=color,geometry=j['geometry'],arms=ac,pairs={arm:dict(delta2=z[arm]['score2']-z['H4']['score2'],diverged=z[arm]['history']!=z['H4']['history']) for arm in ARMS if arm!='H4'}))
    assert dict(ct)==meta['counts'],(ct,meta['counts'])
    return rows,dict(a.CT),[(list(k),v) for k,v in a.EX.items()]
def main(mode):
    lock=read(T/(mode+'_LOCK.json'));assert lock['plan']==sha(D/'PLAN.json') and lock['source']==sha(D/'games69.py') and lock['eval_source']==sha(D/'eval69.py') and lock['evidence_source']==sha(D/'evidence69.py') and lock['geometry']==sha(T/'libquartz_geometry7.so')
    assert lock['model']==(None if mode=='DEV' else sha(D/'MODELS.json'))
    pl=read(D/'PLAN.json');rr=[];ct=Counter();ex=[]
    with ProcessPoolExecutor(max_workers=4,mp_context=mp.get_context('spawn')) as pool:
        for r,c,xx in pool.map(shard,[(mode,m) for m in lock['files']]):rr+=r;ct.update(c);ex+=xx
    if mode=='DEV':assert sorted(r['id'] for r in rr)==list(range(547))
    else:
        seeds={'MAIN':SEEDS,'ARCHIVE':EXTRA,'NOVEL':NOVEL,'TRANSFER':TRANSFER}[mode]
        assert {(r['id'],r['seed'],r['color']) for r in rr}=={(j['id'],s,c) for j in pl['jobs'] if j['panel']==mode for s in seeds for c in (-1,1)}
        assert len(rr)==(336 if mode=='MAIN' else 72)
    assert ct['cache_physical']+ct['direct_probe_nn']==lock['counts']['physical'] and ct['cache_logical']+ct['direct_probe_nn']==lock['counts']['logical']
    assert ct['diagnostic_probe_nn']==lock['counts'].get('diagnostic_probe_nn',0)
    out=dict(rows=rr,proof=dict(ct),exact=ex,lock_sha256=sha(T/(mode+'_LOCK.json')),counts=lock['counts'])
    with gzip.open(T/(mode+'_AUDIT.json.gz'),'wt',compresslevel=6) as f:json.dump(out,f,allow_nan=False,separators=(',',':'))
    print(mode,'AUDIT',len(rr),dict(ct),flush=True)
if __name__=='__main__':main(sys.argv[1])
