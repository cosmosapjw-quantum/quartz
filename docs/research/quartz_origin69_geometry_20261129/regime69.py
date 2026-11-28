from plan69 import D,T,read,raw,sha
import json
def main():
    p=read(D/'PLAN.json');lock=read(T/'DEV_LOCK.json');cases=[]
    for meta in lock['files']:
        f=T/meta['file'];assert sha(f)==meta['sha256']
        for z in raw(f):
            j=z['job'];s={reg:{k:g['score2'] for k,g in gs.items()} for reg,gs in z['games'].items()}
            d={reg:x['VOTE']-x['MA4'] for reg,x in s.items()}
            if d['FREE']*d['MA4']<0:
                a=z['observation']['a'];b=z['observation']['b'];v=dict(id=j['id'],domain=j['domain'],split=j['split'],seed=j['seed'],family=j['family_id'],history=j['history'],moves=[a,b],scores2=s,labels2=d,features=z['observation']['features'],geometry={k:z['observation']['counts'][k] for k in (str(a),str(b))},file=meta['file'],file_sha256=meta['sha256'],suffixes={reg:{k:g['history'][len(j['history']):] for k,g in gs.items()} for reg,gs in z['games'].items()})
                cases.append(v)
    assert len(cases)==1
    p=T/'REGIME_COUNTEREXAMPLE.json';v=dict(scope='fixed two continuations; actual root action comparison, not minimax',cases=cases,lock_sha256=sha(T/'DEV_LOCK.json'))
    if p.exists():assert read(p)==v
    else:p.write_text(json.dumps(v,indent=2,sort_keys=True)+'\n')
    print('actual opposite label case',cases[0]['id'],cases[0]['labels2'])
if __name__=='__main__':main()
